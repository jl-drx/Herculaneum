"""Pure-PyTorch loader for ScrollPrize 3D DINOVOL foundation checkpoints on Colab.

Bypasses ``napari`` and monorepo C++ ``vc_reader`` dependencies by importing only
``dinovol_2.model.model`` directly from ``/content/villa/dinovol``.
Explicitly compliant with ScrollPrize/villa PR #2836 (2 Dec 2026) permitting
released Hugging Face DINOVOL checkpoints for the $150k 3D Ink Detection Prize.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any


@dataclass
class LoadedDinovol:
    backbone: Any
    embed_dim: int
    patch_size: tuple[int, int, int]
    checkpoint_path: Path
    step: int | None
    dense_head: Any = None
    ink_dim: int = 0
    obj_dim: int = 0
    trunk_dim: int = 0


def _ensure_dinovol_path(villa_root: str | Path = "/content/villa") -> None:
    dinovol_dir = str(Path(villa_root) / "dinovol")
    existing = sys.modules.get("dinovol_2")
    if existing is not None and not str(getattr(existing, "__file__", "")).startswith(dinovol_dir):
        for k in list(sys.modules.keys()):
            if k == "dinovol_2" or k.startswith("dinovol_2."):
                del sys.modules[k]
    if sys.path[0] != dinovol_dir:
        if dinovol_dir in sys.path:
            sys.path.remove(dinovol_dir)
        sys.path.insert(0, dinovol_dir)


def _as_3tuple(v: Any) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (int(v), int(v), int(v))
    t = tuple(int(x) for x in v)
    if len(t) != 3:
        raise ValueError(f"Expected 3-tuple, got {v!r}")
    return t


def robust_normalize_ct_3d(ct_arr: Any) -> Any:
    """Exact pure-NumPy replica of ScrollPrize vc_reader/dinovol ``Normalize('robust')``.

    Computes nonzero [p01, p99] percentiles, clips the volume to [p01, p99], subtracts the
    clipped nonzero median, and divides by ``1.4826 * MAD`` (falling back to std / half-span).
    Guaranteed finite output with zero NaNs even on empty or constant crops.
    """
    import numpy as np  # type: ignore

    x = np.asarray(ct_arr, dtype=np.float32)
    nz = x[x > 0]
    if nz.size < 16:
        sd = float(x.std())
        return ((x - float(x.mean())) / (sd if sd >= 1e-6 else 1.0)).astype(np.float32)

    lo, hi = np.percentile(nz, [1.0, 99.0]).astype(np.float32)
    nz_c = np.clip(nz, lo, hi)
    med = float(np.median(nz_c))
    mad = float(np.median(np.abs(nz_c - med)))
    scale = 1.4826 * mad
    if not (np.isfinite(scale) and scale >= 1e-6):
        std = float(nz_c.std())
        span = float(hi) - float(lo)
        scale = std if std >= 1e-6 else (span / 2.0 if span / 2.0 >= 1e-6 else 1.0)
    xc = np.clip(x, lo, hi)
    return ((xc - med) / scale).astype(np.float32)


def load_dinovol_g256_backbone(
    checkpoint_path: str | Path,
    *,
    device: str | Any = "cuda",
    dinovol_refactor_root: str | Path = "/content/villa_dinovol_refactor",
    spatial_shape: tuple[int, int, int] = (160, 160, 160),
    freeze: bool = True,
    load_dense_head: bool = True,
    attention_backend: str = "efficient",
    grad_checkpointing: bool = False,
) -> LoadedDinovol:
    """Load ``scrollprize/g256_compassrope_qknorm_step_781000`` + 384-wide 3D FPN PointDenseHead.

    Explicitly compliant with ScrollPrize/villa PR #2836. Requires the ``dinovol-refactor``
    branch of ``ScrollPrize/villa`` (which provides ``CompassRopePositionEmbedding`` and
    QK-Norm attention). Auto-reloads ``dinovol_2`` modules cleanly if an older branch was
    previously imported in the same Python process.
    """
    import torch  # type: ignore

    dinovol_dir = str(Path(dinovol_refactor_root) / "dinovol")
    if not Path(dinovol_dir).exists():
        raise FileNotFoundError(
            f"dinovol-refactor directory not found at {dinovol_dir}. "
            "Clone with: git clone --depth 1 -b dinovol-refactor --filter=blob:none --sparse "
            "https://github.com/ScrollPrize/villa.git /content/villa_dinovol_refactor && "
            "git -C /content/villa_dinovol_refactor sparse-checkout set dinovol"
        )
    # Ensure we import from dinovol-refactor rather than a stale dinovol_2 module in sys.modules
    existing = sys.modules.get("dinovol_2")
    if existing is not None and not str(getattr(existing, "__file__", "")).startswith(dinovol_dir):
        for k in list(sys.modules.keys()):
            if k == "dinovol_2" or k.startswith("dinovol_2."):
                del sys.modules[k]
    if sys.path[0] != dinovol_dir:
        if dinovol_dir in sys.path:
            sys.path.remove(dinovol_dir)
        sys.path.insert(0, dinovol_dir)

    from dinovol_2.model.backbone import build_backbone  # type: ignore
    from dinovol_2.model.model import PointDenseHead  # type: ignore

    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    bcfg = dict(cfg.get("backbone") or {})
    if not bcfg:
        raise ValueError(f"g256 checkpoint {ckpt_path} missing config['backbone']")
    bcfg["grad_checkpointing"] = bool(grad_checkpointing)
    bcfg["attention_backend"] = str(attention_backend)

    t_state = ((ckpt.get("method") or {}).get("state") or {}).get("teacher")
    if not isinstance(t_state, dict):
        raise ValueError(f"g256 checkpoint {ckpt_path} missing method['state']['teacher']")

    backbone_state = {
        k.replace("backbone.", "", 1): v
        for k, v in t_state.items()
        if k.startswith("backbone.")
    }
    backbone = build_backbone(bcfg)
    backbone.load_state_dict(backbone_state, strict=True)

    patch_size = _as_3tuple(bcfg.get("patch_size", (8, 8, 8)))
    backbone.global_crops_size = spatial_shape
    backbone.local_crops_size = spatial_shape
    ref_shape = tuple(s // p for s, p in zip(spatial_shape, patch_size))
    backbone.global_ref_feat_shape = ref_shape
    backbone.local_ref_feat_shape = ref_shape

    embed_dim = int(getattr(backbone, "embed_dim", bcfg.get("embed_dim", 480)))
    dense_head = None
    ink_dim = 0
    obj_dim = 0
    trunk_dim = 0
    dense_state = {
        k.replace("dense_head.", "", 1): v
        for k, v in t_state.items()
        if k.startswith("dense_head.")
    }
    if load_dense_head and dense_state:
        backbone.return_embed_skips = True
        head_cfg = ((cfg.get("method") or {}).get("object_losses") or {}).get("head") or {}
        hidden_dim = int(head_cfg.get("hidden_dim", 384))
        out_dim = int(head_cfg.get("out_dim", 64))
        ink_dim = int(head_cfg.get("ink_dim", 32))
        fpn_dim = int(dense_state["fpn_in.weight"].shape[0]) if "fpn_in.weight" in dense_state else 64
        dense_head = PointDenseHead(
            embed_dim,
            backbone.down_projection.skip_channels,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            ink_dim=ink_dim,
            fpn_dim=fpn_dim,
        )
        dense_head.load_state_dict(dense_state, strict=True)
        obj_dim = out_dim
        trunk_dim = hidden_dim

    dev = torch.device(device)
    backbone = backbone.to(dev)
    if dense_head is not None:
        dense_head = dense_head.to(dev)
    if freeze:
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        if dense_head is not None:
            dense_head.eval()
            for p in dense_head.parameters():
                p.requires_grad_(False)

    return LoadedDinovol(
        backbone=backbone,
        embed_dim=embed_dim,
        patch_size=patch_size,
        checkpoint_path=ckpt_path,
        step=ckpt.get("step"),
        dense_head=dense_head,
        ink_dim=ink_dim,
        obj_dim=obj_dim,
        trunk_dim=trunk_dim,
    )


def load_dinovol_backbone(
    checkpoint_path: str | Path,
    *,
    device: str | Any = "cuda",
    villa_root: str | Path = "/content/villa",
    spatial_shape: tuple[int, int, int] = (128, 128, 128),
    freeze: bool = True,
    load_dense_head: bool = True,
) -> LoadedDinovol:
    """Load a Hugging Face DINOVOL teacher checkpoint including its 3D FPN PointDenseHead."""
    import torch  # type: ignore

    _ensure_dinovol_path(villa_root)
    from dinovol_2.model.model import (  # type: ignore
        DinoVitStudentTeacher,
        PointDenseHead,
        _upgrade_weight_norm_state_dict_keys,
    )

    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError(f"DINOVOL checkpoint {ckpt_path} missing config['model']")

    # Extract teacher.backbone.* weights
    branch_state = ckpt.get("teacher") or ckpt.get("student")
    if not isinstance(branch_state, dict):
        raise ValueError(f"DINOVOL checkpoint {ckpt_path} missing teacher/student state")

    backbone_state = {
        k.replace("backbone.", "", 1): v
        for k, v in branch_state.items()
        if k.startswith("backbone.")
    }
    if not backbone_state:
        raise ValueError(f"No backbone.* keys found in {ckpt_path}")
    backbone_state = _upgrade_weight_norm_state_dict_keys(backbone_state)

    backbone = DinoVitStudentTeacher._build_backbone(model_cfg)
    backbone.load_state_dict(backbone_state, strict=True)

    patch_size = _as_3tuple(model_cfg.get("patch_size", (8, 8, 8)))
    if getattr(backbone, "embedding_type", "default") == "deeper":
        backbone.global_crops_size = spatial_shape
        backbone.local_crops_size = spatial_shape
        ref_shape = tuple(s // p for s, p in zip(spatial_shape, patch_size))
        backbone.global_ref_feat_shape = ref_shape
        backbone.local_ref_feat_shape = ref_shape

    dense_head = None
    ink_dim = 0
    obj_dim = 0
    trunk_dim = 0
    dense_cfg = model_cfg.get("dense_head") or {}
    dense_state = {
        k.replace("dense_head.", "", 1): v
        for k, v in branch_state.items()
        if k.startswith("dense_head.")
    }
    if load_dense_head and dense_cfg.get("enabled", False) and dense_state:
        backbone.return_embed_skips = True
        embed_dim = int(getattr(backbone, "embed_dim", model_cfg.get("embed_dim", 480)))
        hidden_dim = int(dense_cfg.get("hidden_dim", 256))
        out_dim = int(dense_cfg.get("out_dim", 64))
        ink_dim = int(dense_cfg.get("ink_dim", min(32, out_dim)))
        fpn_dim = dense_cfg.get("fpn_dim")
        dense_head = PointDenseHead(
            embed_dim,
            backbone.down_projection.skip_channels,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            ink_dim=ink_dim,
            fpn_dim=int(fpn_dim) if fpn_dim is not None else None,
        )
        dense_head.load_state_dict(dense_state, strict=True)
        obj_dim = out_dim
        trunk_dim = hidden_dim

    dev = torch.device(device)
    backbone = backbone.to(dev)
    if dense_head is not None:
        dense_head = dense_head.to(dev)
    if freeze:
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        if dense_head is not None:
            dense_head.eval()
            for p in dense_head.parameters():
                p.requires_grad_(False)

    embed_dim = int(getattr(backbone, "embed_dim", model_cfg.get("embed_dim", 480)))
    return LoadedDinovol(
        backbone=backbone,
        embed_dim=embed_dim,
        patch_size=patch_size,
        checkpoint_path=ckpt_path,
        step=ckpt.get("step"),
        dense_head=dense_head,
        ink_dim=ink_dim,
        obj_dim=obj_dim,
        trunk_dim=trunk_dim,
    )


def extract_dinovol_point_features(
    loaded: LoadedDinovol,
    ct_BDHW: Any,
    pts_list: list[Any],
    *,
    amp_dtype: Any = None,
    norm_mode: str = "zscore",
) -> dict[str, Any]:
    """Extract full-resolution PointDenseHead features (ink [32], dense [64], fpn/skips) at query points.

    Uses the checkpoint's pretrained 640k-step 3D FPN + CNN skips (stride 1, 2, 4) + ViT tokens.
    Returns concatenated tensors across the batch matching ``_sample_field_batch`` order.
    """
    import torch  # type: ignore

    if loaded.dense_head is None:
        raise RuntimeError("LoadedDinovol has no dense_head; pass load_dense_head=True")

    B, D, H, W = ct_BDHW.shape
    pz, py, px = loaded.patch_size
    token_shape = (D // pz, H // py, W // px)

    x = ct_BDHW.float()
    if norm_mode == "zscore":
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
        x = (x - mean) / std
    elif norm_mode == "zscore_nonzero":
        # Z-score over non-zero CT voxels only (ignoring masked background zeros)
        out_x = []
        for b in range(B):
            xb = x[b]
            nz = xb > 0
            if nz.any():
                m = xb[nz].mean()
                s = xb[nz].std().clamp(min=1e-5)
                out_x.append((xb - m) / s)
            else:
                out_x.append(xb)
        x = torch.stack(out_x, dim=0)
    elif norm_mode == "u8":
        x = x * 255.0
    elif norm_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")
    x = x.unsqueeze(1)  # [B, 1, D, H, W]

    captured_trunk: list[Any] = []

    def _trunk_hook(_mod: Any, _inp: Any, output: Any) -> None:
        captured_trunk.append(output.detach())

    hook_handle = loaded.dense_head.trunk_norm.register_forward_hook(_trunk_hook)
    try:
        use_amp = (amp_dtype is not None) and (ct_BDHW.device.type == "cuda")
        with torch.amp.autocast(device_type=ct_BDHW.device.type, dtype=amp_dtype, enabled=use_amp):
            out = loaded.backbone.forward_features(x)
            skips = out["embed_skips"]
            patch_tokens = out.get("x_norm_patchtokens")
            if patch_tokens is None:
                patch_tokens = out.get("patch_tokens")
            if patch_tokens is None:
                n_patches = token_shape[0] * token_shape[1] * token_shape[2]
                full = out.get("x_prenorm") or out.get("x_norm")
                patch_tokens = full[:, -n_patches:, :]
            token_grid = patch_tokens.reshape(B, *token_shape, patch_tokens.shape[-1])

            ink_parts, dense_parts, tok_parts, trunk_parts = [], [], [], []
            for k, pts in enumerate(pts_list):
                captured_trunk.clear()
                # pts: [P, 3] in zyx input-voxel coordinates -> [1, P, 3]
                pts_b = pts.unsqueeze(0).to(device=ct_BDHW.device, dtype=torch.float32)
                skips_k = [s[k : k + 1] for s in skips]
                res_k = loaded.dense_head.forward_points(
                    token_grid[k : k + 1],
                    skips_k,
                    pts_b,
                    (D, H, W),
                )
                ink_parts.append(res_k["ink"][0])
                dense_parts.append(res_k["dense"][0])
                tok_parts.append(res_k["tokens"][0])
                if captured_trunk:
                    trunk_parts.append(captured_trunk[-1][0])
    finally:
        hook_handle.remove()

    result = {
        "ink": torch.cat(ink_parts, dim=0),
        "dense": torch.cat(dense_parts, dim=0),
        "tokens": torch.cat(tok_parts, dim=0),
    }
    if trunk_parts:
        result["trunk"] = torch.cat(trunk_parts, dim=0)
    return result


def extract_dinovol_grid(
    loaded: LoadedDinovol,
    ct_BDHW: Any,
    *,
    amp_dtype: Any = None,
    norm_mode: str = "zscore",
) -> Any:
    """Extract 3D spatial feature grid ``[B, C_dino, D//p, H//p, W//p]`` from raw CT [0, 1]."""
    import torch  # type: ignore

    B, D, H, W = ct_BDHW.shape
    pz, py, px = loaded.patch_size
    gd, gh, gw = D // pz, H // py, W // px

    x = ct_BDHW.float()
    if norm_mode == "zscore":
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
        x = (x - mean) / std
    elif norm_mode == "u8":
        x = x * 255.0
    elif norm_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")
    x = x.unsqueeze(1)  # [B, 1, D, H, W]

    use_amp = (amp_dtype is not None) and (ct_BDHW.device.type == "cuda")
    with torch.amp.autocast(device_type=ct_BDHW.device.type, dtype=amp_dtype, enabled=use_amp):
        out = loaded.backbone.forward_features(x)

    # Handle dict or tensor return conventions across dinovol v2/v3
    if isinstance(out, dict):
        tokens = (
            out.get("x_norm_patchtokens")
            if out.get("x_norm_patchtokens") is not None
            else out.get("patch_tokens")
        )
        if tokens is None:
            # Fallback: strip CLS/register tokens from full token sequence
            full = out.get("x_prenorm") or out.get("x_norm")
            n_patches = gd * gh * gw
            tokens = full[:, -n_patches:, :]
    else:
        n_patches = gd * gh * gw
        tokens = out[:, -n_patches:, :] if out.ndim == 3 else out

    if tokens.ndim == 3:
        # [B, gd*gh*gw, C] -> [B, C, gd, gh, gw]
        grid = tokens.transpose(1, 2).reshape(B, -1, gd, gh, gw)
    elif tokens.ndim == 5:
        grid = tokens
    else:
        raise RuntimeError(f"Unexpected DINOVOL token shape: {tuple(tokens.shape)}")
    return grid
