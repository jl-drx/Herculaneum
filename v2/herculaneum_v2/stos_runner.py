"""Pure-Python 3.10-3.14 Colab runner for ScrollPrize ``stos`` 3D volumetric inference.

Imports only pure-PyTorch ``vesuvius.ink_detection.stos.model`` (bypassing the
monorepo C++ ``vc_reader`` / Python 3.14 ``pyproject.toml`` constraint) and reads
public S3 OME-Zarr volumes directly via ``zarr`` + ``fsspec``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any


def load_stos_model_module(villa_root: str | Path = "/content/villa") -> Any:
    """Load ``stos/model.py`` directly without triggering ``vesuvius/__init__.py``."""
    model_py = Path(villa_root) / "vesuvius" / "src" / "vesuvius" / "ink_detection" / "stos" / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(f"Missing stos model.py at {model_py}")
    mod_name = "_herculaneum_stos_model"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(model_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {model_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def open_s3_zarr_array(zarr_url: str, *, resolution: int = 0) -> Any:
    """Open a public HTTPS S3 OME-Zarr level array in pure Python (zarr v2 or v3)."""
    import fsspec  # type: ignore
    import zarr  # type: ignore

    url = zarr_url.rstrip("/")
    # Works cleanly for both zarr 2.x and zarr 3.x with fsspec HTTPS store
    fs = fsspec.filesystem("https")
    store = fs.get_mapper(f"{url}/{resolution}")
    try:
        return zarr.open_array(store=store, mode="r")
    except Exception:
        # Zarr v3 fallback using RemoteStore / direct URL
        return zarr.open_array(f"{url}/{resolution}", mode="r")


def infer_stos_bbox(
    stos_ckpt: str | Path,
    zarr_url: str,
    bbox_zyx: tuple[int, int, int, int, int, int],
    *,
    voxel_spacing_um: float = 8.64,
    resolution: int = 0,
    output_stride: int = 4,
    batch_size: int = 2,
    precision: str = "float16",
    villa_root: str | Path = "/content/villa",
    device: str | None = None,
) -> Any:
    """Run Gaussian-blended 3D sliding-window ``stos`` inference over a raw CT bbox.

    Returns a float32 numpy array of ink probabilities ``prob_DHW`` at
    ``output_stride`` subsampling.
    """
    import numpy as np  # type: ignore
    import torch  # type: ignore

    sm = load_stos_model_module(villa_root)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=dev)
    model.eval()

    side = int(model.config.view_side)  # 128
    f_stride = int(model.config.field_stride)  # 4
    step = side // 2

    z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
    arr = open_s3_zarr_array(zarr_url, resolution=resolution)
    raw_u8 = np.asarray(arr[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
    D, H, W = raw_u8.shape

    # Output grid at output_stride
    oD = max(1, (D + output_stride - 1) // output_stride)
    oH = max(1, (H + output_stride - 1) // output_stride)
    oW = max(1, (W + output_stride - 1) // output_stride)
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)

    def _starts(span: int) -> list[int]:
        if span <= side:
            return [0]
        s = list(range(0, span - side + 1, step))
        if s[-1] < span - side:
            s.append(span - side)
        return s

    origins = [
        (sz, sy, sx)
        for sz in _starts(D)
        for sy in _starts(H)
        for sx in _starts(W)
    ]

    # 3D Gaussian blending window at field resolution
    g_side = side // f_stride
    sigma = g_side / 4.0
    ax = np.arange(g_side, dtype=np.float64) - (g_side - 1) / 2.0
    g1 = np.exp(-(ax**2) / (2.0 * sigma**2))
    g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
    use_amp = dev.type == "cuda" and precision in {"bfloat16", "float16"}

    with torch.no_grad():
        for i in range(0, len(origins), batch_size):
            batch_origins = origins[i : i + batch_size]
            crops = []
            valids = []
            for sz, sy, sx in batch_origins:
                sub = raw_u8[sz : sz + side, sy : sy + side, sx : sx + side]
                pad_d = side - sub.shape[0]
                pad_h = side - sub.shape[1]
                pad_w = side - sub.shape[2]
                if pad_d or pad_h or pad_w:
                    sub = np.pad(sub, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
                crops.append(sub.astype(np.float32) / 255.0)
                valids.append(sub > 0)

            ct_t = torch.from_numpy(np.stack(crops, axis=0)).to(dev)
            val_t = torch.from_numpy(np.stack(valids, axis=0)).to(dev)
            sp_t = torch.full((len(batch_origins),), float(voxel_spacing_um), device=dev)

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                field_BCDHW = model(ct_t, val_t, sp_t)
                B, C, fd, fh, fw = field_BCDHW.shape
                flat_QC = field_BCDHW.permute(0, 2, 3, 4, 1).reshape(-1, C)
                logit_BDHW = sm.ink_logits(model.ink, flat_QC).view(B, fd, fh, fw)

            logits_np = logit_BDHW.float().cpu().numpy()
            for k, (sz, sy, sx) in enumerate(batch_origins):
                oz0 = sz // output_stride
                oy0 = sy // output_stride
                ox0 = sx // output_stride
                oz1 = min(oD, oz0 + logits_np.shape[1])
                oy1 = min(oH, oy0 + logits_np.shape[2])
                ox1 = min(oW, ox0 + logits_np.shape[3])
                ld, lh, lw = oz1 - oz0, oy1 - oy0, ox1 - ox0
                w_sub = g3[:ld, :lh, :lw]
                accum[oz0:oz1, oy0:oy1, ox0:ox1] += logits_np[k, :ld, :lh, :lw] * w_sub
                weights[oz0:oz1, oy0:oy1, ox0:ox1] += w_sub

    prob = np.full((oD, oH, oW), np.nan, dtype=np.float32)
    mask = weights > 0
    avg_logit = np.clip(accum[mask] / weights[mask], -40.0, 40.0)
    prob[mask] = (1.0 / (1.0 + np.exp(-avg_logit))).astype(np.float32)
    return prob
