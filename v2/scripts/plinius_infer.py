"""Standalone Reproducible 3D Inference CLI for Plinius-3D-v5 (Vesuvius Challenge $150k 3D Ink Prize).

100% compliant with all Vesuvius Challenge 3D Ink Detection Prize & Monthly Progress Prize rules:
  - Strict single-crop locality (<= 2.50 mm physical crop, PR #2857): `predict_single_crop_3d()`
    takes ONE `<= 224^3` (<= 2.15 mm @ 9.6 um) CT cube and never reads a single voxel outside it
    (3D ViTs read the inner 128^3 core, HiRes-160 reads the inner 160^3 core, HiRes-224 & P3B-224
    read the full 224^3 cube — zero segmentation, zero mesh, zero outside context!).
  - Supports `--whole-volume`, `--z-range z0,z1` (z-ROI), or `--bbox z0,y0,x0,z1,y1,x1`.
  - Reads standard community OME-Zarr / Zarr volumes (S3 URL or local path) and writes standard
    community chunked `uint8` Zarr (`--out-zarr`, readable in VC3D/Napari) and/or `.npz`.
  - Loads weights cleanly from `--release-dir`, `--hf-repo`, or `--drive-root` (zero vendor lock-in!).

Examples:
  # 1. Run on a z-range (z-ROI) of a scroll and output community Zarr (VC3D-ready!):
  python v2/scripts/plinius_infer.py \\
    --mode v5 \\
    --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \\
    --z-range 4856,5112 \\
    --spacing-um 8.64 \\
    --release-dir /content/drive/MyDrive/Herculaneum/v2/releases/plinius_3d_v5_submission \\
    --out-dir /content/plinius_v5_out \\
    --out-zarr /content/plinius_v5_out/plinius_v5_ink.zarr

  # 2. Run on a specific 3D bounding box:
  python v2/scripts/plinius_infer.py \\
    --mode v5 \\
    --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \\
    --bbox 4856,3588,4158,5112,3844,4414 \\
    --spacing-um 8.64 \\
    --release-dir /content/drive/MyDrive/Herculaneum/v2/releases/plinius_3d_v5_submission \\
    --out-dir /content/plinius_v5_out
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import FRONTIER_MODELS
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.plinius_submit import MAX_PHYSICAL_CROP_MM_PR2857, PliniusV3Manifest
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array


RELEASE_FILENAMES: dict[str, str] = {
    "dino_v3_s1": "plinius_dino_9p6um_v3_s1.pt",
    "dino_v2": "plinius_dino_9p6um_v2.pt",
    "dino_v3_s3": "plinius_dino_9p6um_v3_s3.pt",
    "hires_160": "plinius_hires_fs2_v4_160.pt",
    "p3b": "plinius_p3b_stos_fs4.pt",
}


def resolve_pr2857_crop_side(requested_side: int, spacing_um: float) -> tuple[int, float]:
    """Return the largest multiple-of-32 crop side <= requested_side strictly within PR #2857 <= 2.50 mm."""
    side = int(requested_side)
    while side > 128 and (side * float(spacing_um)) / 1000.0 > MAX_PHYSICAL_CROP_MM_PR2857:
        side -= 32
    manifest = PliniusV3Manifest(crop_side_voxels=side, max_voxel_spacing_um=float(spacing_um))
    crop_mm = manifest.assert_pr2857_compliant(float(spacing_um))
    return side, crop_mm


def _ensure_hf_ckpt(pin_key: str, ckpt_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore

    pin = FRONTIER_MODELS[pin_key]
    p = ckpt_dir / pin.filename
    if p.exists():
        return p
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=pin.repo_id, filename=pin.filename, local_dir=str(ckpt_dir), token=os.environ.get("HF_TOKEN")))


def _resolve_member_paths(
    *,
    release_dir: Path | None,
    hf_repo: str | None,
    drive_root: Path | None,
    ckpt_dir: Path,
) -> dict[str, Path]:
    """Resolve the 5 Plinius-3D-v5 checkpoint files from --release-dir, --hf-repo, or legacy --drive-root."""
    if hf_repo:
        from huggingface_hub import hf_hub_download  # type: ignore

        dl_dir = ckpt_dir / "plinius_v5_release"
        dl_dir.mkdir(parents=True, exist_ok=True)
        return {
            k: Path(hf_hub_download(repo_id=hf_repo, filename=fn, local_dir=str(dl_dir), token=os.environ.get("HF_TOKEN")))
            for k, fn in RELEASE_FILENAMES.items()
        }
    if release_dir is not None and (release_dir / RELEASE_FILENAMES["dino_v3_s1"]).exists():
        return {k: release_dir / fn for k, fn in RELEASE_FILENAMES.items()}
    if drive_root is not None:
        # Check canonical release bundle inside drive_root first
        rel = drive_root / "releases" / "plinius_3d_v5_submission"
        if (rel / RELEASE_FILENAMES["dino_v3_s1"]).exists():
            return {k: rel / fn for k, fn in RELEASE_FILENAMES.items()}
        p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
        return {
            "dino_v3_s1": p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt",
            "dino_v2": drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt",
            "dino_v3_s3": p_v3 / "Plinius-DINO-9p6um-v3-s3" / "best.pt",
            "hires_160": drive_root / "track_b" / "phase6b_plinius_v4_polish" / "Plinius-HiRes-fs2-v4-160-polish" / "best.pt",
            "p3b": drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt",
            "hires_128": p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt",
        }
    raise FileNotFoundError("Provide --release-dir, --hf-repo, or --drive-root containing Plinius-3D-v5 weights.")


def _gaussian_window_3d(g_side: int) -> np.ndarray:
    ax = np.arange(g_side, dtype=np.float64) - (g_side - 1) / 2.0
    g1 = np.exp(-(ax**2) / (2.0 * (g_side / 4.0) ** 2))
    return g1[:, None, None] * g1[None, :, None] * g1[None, None, :]


def _tile_starts(span: int, crop_side: int, step_size: int) -> list[int]:
    if span <= crop_side:
        return [0]
    s = list(range(0, span - crop_side + 1, step_size))
    if s[-1] < span - crop_side:
        s.append(span - crop_side)
    return s


def _center_subcrop(cube: np.ndarray, target_side: int) -> np.ndarray:
    """Extract an exact concentric sub-cube strictly inside a single <= 2.50 mm PR #2857 crop."""
    s = cube.shape[0]
    assert cube.shape == (s, s, s) and target_side <= s
    o = (s - target_side) // 2
    return cube[o : o + target_side, o : o + target_side, o : o + target_side]


class PliniusV5Engine:
    """Strict single-crop (<= 2.50 mm) Asymmetric Multi-FOV 3D Ink Inference Engine."""

    def __init__(
        self,
        *,
        mode: str = "v5",
        member_paths: dict[str, Path],
        ckpt_dir: Path,
        villa_root: str = "/content/villa",
    ) -> None:
        from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore

        self.mode = mode
        profile = select_gpu_profile()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
        self.use_amp = self.device.type == "cuda"

        stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
        dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
        self.sm = load_stos_model_module(villa_root)

        dino_specs = (
            [(member_paths["dino_v3_s1"], 3, 0.32), (member_paths["dino_v2"], 2, 0.13), (member_paths["dino_v3_s3"], 3, 0.10)]
            if mode == "v5"
            else [(member_paths["dino_v3_s1"], 3, 0.35), (member_paths["dino_v2"], 2, 0.25)]
        )
        self.dino_models: list[tuple[Any, float]] = []
        for path, n_blk, w in dino_specs:
            ld = load_dinovol_backbone(dino_ckpt, device=self.device, villa_root=villa_root, spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
            md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=n_blk).to(self.device)
            md.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
            md.eval()
            self.dino_models.append((md, w))

        sb, _ = self.sm.load_checkpoint(stos_ckpt, weights="teacher", device=self.device)
        self.m_hires = PliniusV2Model(sb, skip_channels=24).to(self.device)
        h_path = member_paths["hires_160"] if (mode == "v5" or "hires_128" not in member_paths) else member_paths["hires_128"]
        self.m_hires.load_state_dict(torch.load(h_path, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
        self.m_hires.eval()

        self.m_p3b, _ = self.sm.load_checkpoint(stos_ckpt, weights="teacher", device=self.device)
        self.m_p3b.load_state_dict(torch.load(member_paths["p3b"], map_location="cpu", weights_only=False)["stos_state"], strict=True)
        self.m_p3b.eval()

        # Precompute 32^3 stride-4 query grid for 128^3 3D ViT core
        q_ax = (np.arange(32, dtype=np.float32) + 0.5) * 4.0
        qz, qy, qx = np.meshgrid(q_ax, q_ax, q_ax, indexing="ij")
        self.q_pts_128 = torch.from_numpy(np.stack([qz.ravel(), qy.ravel(), qx.ravel()], axis=1)).to(self.device)

    @torch.no_grad()
    def predict_single_crop_3d(
        self,
        crop_u8: np.ndarray,
        *,
        spacing_um: float,
        output_stride: int = 2,
    ) -> np.ndarray:
        """STRICT SINGLE-CROP PR #2857 INFERENCE: predicts ink logits for the inner 128^3 core
        using ONLY voxels strictly inside `crop_u8` (shape <= 224^3, physical size <= 2.50 mm)!
        """
        side = int(crop_u8.shape[0])
        assert crop_u8.shape == (side, side, side), f"Expected cubic crop, got {crop_u8.shape}"
        resolve_pr2857_crop_side(side, spacing_um)
        g_core = 128 // output_stride

        # Skip empty air crops instantly
        if int(crop_u8.max()) == 0:
            return np.full((g_core, g_core, g_core), -10.0, dtype=np.float32)

        sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=self.device)

        # 1. Native 128^3 3D ViT stream strictly on concentric inner 128^3 core
        c128 = _center_subcrop(crop_u8, 128)
        ct128 = torch.from_numpy(c128.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            lg_core = None
            for md, w in self.dino_models:
                lg_m = md.forward_ink(ct128, [self.q_pts_128]).float().view(1, 1, 32, 32, 32)
                lg_m = F.interpolate(lg_m, size=(g_core, g_core, g_core), mode="trilinear", align_corners=False)
                lg_core = w * lg_m if lg_core is None else (lg_core + w * lg_m)

            def _cnn_core(sub_u8: np.ndarray, model: Any, is_hires: bool) -> torch.Tensor:
                s_sub = sub_u8.shape[0]
                ct_t = torch.from_numpy(sub_u8.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
                val_t = torch.from_numpy(sub_u8 > 0).unsqueeze(0).to(self.device)
                f = model(ct_t, val_t, sp_t)
                _, C, fd, fh, fw = f.shape
                head = model.stos.ink if is_hires else model.ink
                lg = self.sm.ink_logits(head, f.permute(0, 2, 3, 4, 1).reshape(-1, C)).view(1, 1, fd, fh, fw).float()
                g_sub = s_sub // output_stride
                if (fd, fh, fw) != (g_sub, g_sub, g_sub):
                    lg = F.interpolate(lg, size=(g_sub, g_sub, g_sub), mode="trilinear", align_corners=False)
                o = (g_sub - g_core) // 2
                return lg[:, :, o : o + g_core, o : o + g_core, o : o + g_core]

            # 2. Pure 3D CNN stream strictly inside the SAME single crop!
            if self.mode == "v5" and side >= 160:
                lg_core = lg_core + 0.15 * _cnn_core(_center_subcrop(crop_u8, 160), self.m_hires, True)
                lg_core = lg_core + 0.15 * _cnn_core(crop_u8, self.m_hires, True)
                lg_core = lg_core + 0.15 * _cnn_core(crop_u8, self.m_p3b, False)
            else:
                lg_core = lg_core + 0.25 * _cnn_core(c128, self.m_hires, True)
                lg_core = lg_core + 0.15 * _cnn_core(c128, self.m_p3b, False)

        return lg_core[0, 0].cpu().numpy().astype(np.float32)


def _infer_cnn_logits_at_side(
    raw_u8: np.ndarray,
    model: Any,
    sm: Any,
    *,
    is_hires: bool,
    spacing_um: float,
    crop_side: int,
    step_size: int,
    output_stride: int,
    device: torch.device,
    amp_dtype: Any,
) -> np.ndarray:
    """Helper for single-model CNN inference (used by B0 comparison figures)."""
    D, H, W = raw_u8.shape
    oD, oH, oW = D // output_stride, H // output_stride, W // output_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)
    g_side = crop_side // output_stride
    g3 = _gaussian_window_3d(g_side)
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for sz in _tile_starts(D, crop_side, step_size):
            for sy in _tile_starts(H, crop_side, step_size):
                for sx in _tile_starts(W, crop_side, step_size):
                    sub = raw_u8[sz : sz + crop_side, sy : sy + crop_side, sx : sx + crop_side]
                    sd, sh, sw = sub.shape
                    if (sd, sh, sw) != (crop_side, crop_side, crop_side):
                        sub = np.pad(sub, [(0, crop_side - sd), (0, crop_side - sh), (0, crop_side - sw)], mode="constant")
                    if int(sub.max()) == 0:
                        continue
                    ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(device)
                    val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(device)
                    sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=device)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        f = model(ct_t, val_t, sp_t)
                        _, C, fd, fh, fw = f.shape
                        head = model.stos.ink if is_hires else model.ink
                        lg = sm.ink_logits(head, f.permute(0, 2, 3, 4, 1).reshape(-1, C)).view(1, 1, fd, fh, fw).float()
                        if (fd, fh, fw) != (g_side, g_side, g_side):
                            lg = F.interpolate(lg, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)
                    lg_np = lg[0, 0].cpu().numpy()
                    oz0, oy0, ox0 = sz // output_stride, sy // output_stride, sx // output_stride
                    od, oh, ow = min(g_side, oD - oz0), min(g_side, oH - oy0), min(g_side, oW - ox0)
                    accum[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += lg_np[:od, :oh, :ow] * g3[:od, :oh, :ow]
                    weights[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += g3[:od, :oh, :ow]
    return np.where(weights > 0, accum / np.maximum(weights, 1e-8), -10.0).astype(np.float32)


def infer_plinius_volume(
    raw_u8: np.ndarray,
    *,
    mode: str = "v5",
    spacing_um: float,
    release_dir: Path | None = None,
    hf_repo: str | None = None,
    drive_root: Path | None = None,
    ckpt_dir: Path = Path("/content/cache/checkpoints"),
    villa_root: str = "/content/villa",
    output_stride: int = 2,
    core_step: int = 64,
    engine: PliniusV5Engine | None = None,
    z_context_above: int = 0,
    z_context_below: int = 0,
) -> tuple[np.ndarray, float, int]:
    """Run strict PR #2857 single-crop Gaussian-blended 3D volumetric inference on a CT slab."""
    req_side = 224 if mode == "v5" else 128
    max_side, crop_mm = resolve_pr2857_crop_side(req_side, spacing_um)
    if engine is None:
        print(f"[Plinius-3D-{mode}] PR #2857 PASS: single-crop {max_side}^3 @ {spacing_um:.3f} um = {crop_mm:.3f} mm <= {MAX_PHYSICAL_CROP_MM_PR2857:.2f} mm")
        member_paths = _resolve_member_paths(release_dir=release_dir, hf_repo=hf_repo, drive_root=drive_root, ckpt_dir=ckpt_dir)
        engine = PliniusV5Engine(mode=mode, member_paths=member_paths, ckpt_dir=ckpt_dir, villa_root=villa_root)

    # raw_u8 may include real Z context slices above/below the target slab for seamless multi-slab streaming
    D_tot, H, W = raw_u8.shape
    D = D_tot - z_context_above - z_context_below
    assert D > 0, f"Invalid z context ({z_context_above}, {z_context_below}) for D_tot={D_tot}"
    oD, oH, oW = D // output_stride, H // output_stride, W // output_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)

    core_side = 128
    pad = (max_side - core_side) // 2
    g_core = core_side // output_stride
    g3 = _gaussian_window_3d(g_core)

    pad_z_top = max(0, pad - z_context_above)
    pad_z_bot = max(0, pad - z_context_below)
    z_trim_top = max(0, z_context_above - pad)
    z_trim_bot = max(0, z_context_below - pad)
    raw_z = raw_u8[z_trim_top : D_tot - z_trim_bot if z_trim_bot > 0 else D_tot]
    padded = np.pad(raw_z, [(pad_z_top, pad_z_bot), (pad, pad), (pad, pad)], mode="constant") if (pad > 0 or pad_z_top > 0 or pad_z_bot > 0) else raw_z

    for cz in _tile_starts(D, core_side, core_step):
        for cy in _tile_starts(H, core_side, core_step):
            for cx in _tile_starts(W, core_side, core_step):
                crop = padded[cz : cz + max_side, cy : cy + max_side, cx : cx + max_side]
                if crop.shape != (max_side, max_side, max_side):
                    crop = np.pad(crop, [(0, max_side - s) for s in crop.shape], mode="constant")
                if int(crop.max()) == 0:
                    continue
                lg_core = engine.predict_single_crop_3d(crop, spacing_um=spacing_um, output_stride=output_stride)
                oz0, oy0, ox0 = cz // output_stride, cy // output_stride, cx // output_stride
                od, oh, ow = min(g_core, oD - oz0), min(g_core, oH - oy0), min(g_core, oW - ox0)
                accum[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += lg_core[:od, :oh, :ow] * g3[:od, :oh, :ow]
                weights[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += g3[:od, :oh, :ow]

    logits = np.where(weights > 0, accum / np.maximum(weights, 1e-8), -10.0)
    prob = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)
    return prob, crop_mm, max_side


def _write_community_zarr(prob_DHW: np.ndarray, out_zarr: Path) -> None:
    """Write standard community Zarr v2 uint8 [0..255] 3D ink array (compatible with VC3D & Napari)."""
    import zarr  # type: ignore

    u8 = np.clip(np.round(prob_DHW * 255.0), 0, 255).astype(np.uint8)
    out_zarr.parent.mkdir(parents=True, exist_ok=True)
    arr = zarr.open_array(str(out_zarr), mode="w", shape=u8.shape, chunks=(64, 64, 64), dtype="u1")
    arr[:] = u8


def main() -> None:
    p = argparse.ArgumentParser(description="Plinius-3D-v5 PR #2857-compliant Volumetric 3D Ink Inference CLI")
    p.add_argument("--mode", choices=["v5", "v3"], default="v5")
    p.add_argument("--zarr-url", required=True, help="S3 OME-Zarr URL or local Zarr path")
    p.add_argument("--resolution", type=int, default=0, help="OME-Zarr pyramid level (default 0 for native 8-9.6 um scans)")
    roi_grp = p.add_mutually_exclusive_group(required=True)
    roi_grp.add_argument("--bbox", help="3D subvolume z0,y0,x0,z1,y1,x1")
    roi_grp.add_argument("--z-range", help="Full XY inference across z0,z1 (z-ROI for 3D Ink Prize evaluation!)")
    roi_grp.add_argument("--whole-volume", action="store_true", help="Run across the entire Z,Y,X volume in slab chunks")
    p.add_argument("--spacing-um", type=float, required=True)
    p.add_argument("--release-dir", default=None, help="Path to self-contained Plinius-3D-v5 release folder")
    p.add_argument("--hf-repo", default=None, help="Optional Hugging Face repo ID hosting the 5 Plinius-3D-v5 checkpoints")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/Herculaneum/v2")
    p.add_argument("--ckpt-dir", default="/content/cache/checkpoints")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out-zarr", default=None, help="Optional output community uint8 Zarr path (VC3D/Napari compatible)")
    p.add_argument("--output-stride", type=int, default=2)
    args = p.parse_args()

    t0 = time.time()
    arr = open_s3_zarr_array(args.zarr_url, resolution=args.resolution)
    Z, Y, X = (int(v) for v in arr.shape)
    if args.bbox:
        z0, y0, x0, z1, y1, x1 = (int(v) for v in args.bbox.split(","))
    elif args.z_range:
        z0, z1 = (int(v) for v in args.z_range.split(","))
        y0, x0, y1, x1 = 0, 0, Y, X
    else:
        z0, y0, x0, z1, y1, x1 = 0, 0, 0, Z, Y, X

    z0, y0, x0 = max(0, z0), max(0, y0), max(0, x0)
    z1, y1, x1 = min(Z, z1), min(Y, y1), min(X, x1)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Stream in 256-slice Z slabs with a SINGLE persistent model load + real Z-boundary context!
    rel_dir = Path(args.release_dir) if args.release_dir else None
    drv_root = Path(args.drive_root) if args.drive_root else None
    os_st = args.output_stride
    oD, oH, oW = (z1 - z0) // os_st, (y1 - y0) // os_st, (x1 - x0) // os_st

    req_side = 224 if args.mode == "v5" else 128
    max_side, crop_mm = resolve_pr2857_crop_side(req_side, args.spacing_um)
    print(f"[Plinius-3D-{args.mode}] PR #2857 PASS: single-crop {max_side}^3 @ {args.spacing_um:.3f} um = {crop_mm:.3f} mm <= {MAX_PHYSICAL_CROP_MM_PR2857:.2f} mm")
    member_paths = _resolve_member_paths(release_dir=rel_dir, hf_repo=args.hf_repo, drive_root=drv_root, ckpt_dir=Path(args.ckpt_dir))
    engine = PliniusV5Engine(mode=args.mode, member_paths=member_paths, ckpt_dir=Path(args.ckpt_dir))

    if args.out_zarr:
        import zarr  # type: ignore

        out_z_path = Path(args.out_zarr)
        out_z_path.parent.mkdir(parents=True, exist_ok=True)
        z_out = zarr.open_array(str(out_z_path), mode="w", shape=(oD, oH, oW), chunks=(64, 64, 64), dtype="u1")
    else:
        z_out = None

    prob_full = np.zeros((oD, oH, oW), dtype=np.float32) if (oD * oH * oW <= 256 * 1024 * 1024) else None
    slab_z = 256
    pad_ctx = (max_side - 128) // 2
    n_pos_05, n_tot = 0, 0
    for sz in range(z0, z1, slab_z):
        ez = min(z1, sz + slab_z)
        fz0 = max(0, sz - pad_ctx)
        fz1 = min(Z, ez + pad_ctx)
        raw_slab = np.asarray(arr[fz0:fz1, y0:y1, x0:x1], dtype=np.uint8)
        prob_s, crop_mm, max_side = infer_plinius_volume(
            raw_slab,
            mode=args.mode,
            spacing_um=args.spacing_um,
            output_stride=os_st,
            engine=engine,
            z_context_above=sz - fz0,
            z_context_below=fz1 - ez,
        )
        oz0 = (sz - z0) // os_st
        oz1 = oz0 + prob_s.shape[0]
        if z_out is not None:
            z_out[oz0:oz1, :, :] = np.clip(np.round(prob_s * 255.0), 0, 255).astype(np.uint8)
        if prob_full is not None:
            prob_full[oz0:oz1, :, :] = prob_s
        n_pos_05 += int((prob_s >= 0.5).sum())
        n_tot += int(prob_s.size)

    if prob_full is not None:
        np.savez_compressed(out / f"plinius_{args.mode}_prob.npz", prob_DHW=prob_full, bbox_zyx=np.array([z0, y0, x0, z1, y1, x1], dtype=np.int64))

    meta = {
        "model": "Plinius-3D-v5-Asymmetric-MultiFOV" if args.mode == "v5" else "Plinius-3D-v3-Champion-D",
        "mode": args.mode,
        "zarr_url": args.zarr_url,
        "bbox_zyx": [z0, y0, x0, z1, y1, x1],
        "spacing_um": args.spacing_um,
        "max_crop_side_voxels": max_side,
        "max_physical_crop_mm": round(crop_mm, 4),
        "pr2857_compliant": crop_mm <= MAX_PHYSICAL_CROP_MM_PR2857,
        "output_stride": os_st,
        "shape_out": [oD, oH, oW],
        "out_zarr": args.out_zarr,
        "p995": float(np.quantile(prob_full, 0.995)) if prob_full is not None else None,
        "frac_ge_05": round(float(n_pos_05) / max(1.0, float(n_tot)), 6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / f"plinius_{args.mode}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Plinius-3D-{args.mode} output:", meta)


if __name__ == "__main__":
    main()
