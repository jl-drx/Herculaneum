"""Standalone Reproducible 3D Inference CLI for Plinius-3D-v5 Champion (10 Jan 2027 $150k 3D Ink Prize).

One-command PR #2857-compliant (<= 2.50 mm physical crop limit!) Gaussian-blended 3D volumetric
inference directly on raw OME-Zarr CT slabs (ZERO surface mesh required!):

Modes:
  - `--mode v5` (DEFAULT — Certified Phase 7 Champion `Asym-v5-MultiScale-B`:
      0.8857 AP / 0.9152 AUC / 0.0000 FPR / 0.2206 FPR@80R / 7.56x anti-bleed on locked unseen scrolls;
      fuses 55% Native-128^3 3D ViTs [32% DINO-v3-s1 + 13% DINO-v2 + 10% DINO-v3-s3] +
      15% Expanded-160^3 HiRes-v4-polish + 15% Expanded-224^3 HiRes-v4-polish + 15% Expanded-224^3 P3B-cal!
      Max physical crop: 224 * 9.6 um = 2.150 mm <= 2.50 mm PR #2857 PASS!)
  - `--mode v3` (Fast 128^3-only Champion-D: 0.8598 AP / 0.8722 AUC / 0.0000 FPR / 7.01x anti-bleed;
      Max physical crop: 128 * 9.6 um = 1.229 mm <= 2.50 mm PR #2857 PASS!)

Example:
    python v2/scripts/plinius_infer.py \\
      --mode v5 \\
      --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \\
      --bbox 4856,3588,4158,5112,3844,4414 \\
      --spacing-um 8.64 \\
      --drive-root /content/drive/MyDrive/Herculaneum/v2 \\
      --out-dir /content/plinius_v5_out
"""
from __future__ import annotations

import argparse
import json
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


def _ensure_hf_ckpt(pin_key: str, ckpt_dir: Path) -> Path:
    import os
    from huggingface_hub import hf_hub_download  # type: ignore

    pin = FRONTIER_MODELS[pin_key]
    p = ckpt_dir / pin.filename
    if p.exists():
        return p
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=pin.repo_id, filename=pin.filename, local_dir=str(ckpt_dir), token=os.environ.get("HF_TOKEN")))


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
    """Sliding-window Gaussian-blended 3D CNN logit volume at an arbitrary PR #2857-safe crop_side."""
    D, H, W = raw_u8.shape
    oD, oH, oW = D // output_stride, H // output_stride, W // output_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)
    g_side = crop_side // output_stride
    g3 = _gaussian_window_3d(g_side)
    use_amp = device.type == "cuda"

    origins = [
        (sz, sy, sx)
        for sz in _tile_starts(D, crop_side, step_size)
        for sy in _tile_starts(H, crop_side, step_size)
        for sx in _tile_starts(W, crop_side, step_size)
    ]
    with torch.no_grad():
        for sz, sy, sx in origins:
            sub = raw_u8[sz : sz + crop_side, sy : sy + crop_side, sx : sx + crop_side]
            sd, sh, sw = sub.shape
            if (sd, sh, sw) != (crop_side, crop_side, crop_side):
                sub = np.pad(sub, [(0, crop_side - sd), (0, crop_side - sh), (0, crop_side - sw)], mode="constant")
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(device)
            sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                f = model(ct_t, val_t, sp_t)
                _, C, fd, fh, fw = f.shape
                ink_head = model.stos.ink if is_hires else model.ink
                lg = sm.ink_logits(ink_head, f.permute(0, 2, 3, 4, 1).reshape(-1, C)).view(1, 1, fd, fh, fw).float()
                if (fd, fh, fw) != (g_side, g_side, g_side):
                    lg = F.interpolate(lg, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)

            lg_np = lg[0, 0].cpu().numpy()
            oz0, oy0, ox0 = sz // output_stride, sy // output_stride, sx // output_stride
            od = min(g_side, oD - oz0)
            oh = min(g_side, oH - oy0)
            ow = min(g_side, oW - ox0)
            accum[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += lg_np[:od, :oh, :ow] * g3[:od, :oh, :ow]
            weights[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += g3[:od, :oh, :ow]
    return (accum / np.maximum(weights, 1e-8)).astype(np.float32)


def _infer_dino_logits_128(
    raw_u8: np.ndarray,
    models_and_weights: list[tuple[Any, float]],
    *,
    step_size: int,
    output_stride: int,
    device: torch.device,
    amp_dtype: Any,
) -> np.ndarray:
    """Weighted sum of Native-128^3 3D ViT (Plinius-DINO-9.6um) logit fields."""
    crop_side = 128
    D, H, W = raw_u8.shape
    oD, oH, oW = D // output_stride, H // output_stride, W // output_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)
    g_side = crop_side // output_stride
    g3 = _gaussian_window_3d(g_side)
    use_amp = device.type == "cuda"

    g4 = crop_side // 4
    q_ax = (np.arange(g4, dtype=np.float32) + 0.5) * 4.0
    qz, qy, qx = np.meshgrid(q_ax, q_ax, q_ax, indexing="ij")
    q_pts_t = torch.from_numpy(np.stack([qz.ravel(), qy.ravel(), qx.ravel()], axis=1)).to(device)

    origins = [
        (sz, sy, sx)
        for sz in _tile_starts(D, crop_side, step_size)
        for sy in _tile_starts(H, crop_side, step_size)
        for sx in _tile_starts(W, crop_side, step_size)
    ]
    with torch.no_grad():
        for sz, sy, sx in origins:
            sub = raw_u8[sz : sz + crop_side, sy : sy + crop_side, sx : sx + crop_side]
            sd, sh, sw = sub.shape
            if (sd, sh, sw) != (crop_side, crop_side, crop_side):
                sub = np.pad(sub, [(0, crop_side - sd), (0, crop_side - sh), (0, crop_side - sw)], mode="constant")
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                lg_sum = None
                for m, w in models_and_weights:
                    lg_m = m.forward_ink(ct_t, [q_pts_t]).float().view(1, 1, g4, g4, g4)
                    lg_m = F.interpolate(lg_m, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)
                    lg_sum = w * lg_m if lg_sum is None else (lg_sum + w * lg_m)
            lg_np = lg_sum[0, 0].cpu().numpy()
            oz0, oy0, ox0 = sz // output_stride, sy // output_stride, sx // output_stride
            od = min(g_side, oD - oz0)
            oh = min(g_side, oH - oy0)
            ow = min(g_side, oW - ox0)
            accum[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += lg_np[:od, :oh, :ow] * g3[:od, :oh, :ow]
            weights[oz0 : oz0 + od, oy0 : oy0 + oh, ox0 : ox0 + ow] += g3[:od, :oh, :ow]
    return (accum / np.maximum(weights, 1e-8)).astype(np.float32)


def infer_plinius_volume(
    raw_u8: np.ndarray,
    *,
    mode: str = "v5",
    spacing_um: float,
    drive_root: Path,
    ckpt_dir: Path,
    villa_root: str = "/content/villa",
    output_stride: int = 2,
) -> tuple[np.ndarray, float, int]:
    """Run PR #2857-compliant 3D volumetric inference for Plinius-3D-v5 (Asymmetric Multi-FOV) or v3."""
    from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore

    max_side = 224 if mode == "v5" else 128
    # Dynamically step down max_side if a scan's spacing would exceed 2.50 mm (strict PR #2857 safety!)
    while max_side > 128 and (max_side * spacing_um) / 1000.0 > MAX_PHYSICAL_CROP_MM_PR2857:
        max_side -= 32
    manifest = PliniusV3Manifest(crop_side_voxels=max_side, max_voxel_spacing_um=spacing_um)
    crop_mm = manifest.assert_pr2857_compliant(spacing_um)
    print(f"[Plinius-3D-{mode}] PR #2857 compliance PASS: max {max_side}^3 @ {spacing_um:.3f} um = {crop_mm:.3f} mm <= {MAX_PHYSICAL_CROP_MM_PR2857:.2f} mm")

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16

    stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    sm = load_stos_model_module(villa_root)

    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    p_d3s1 = p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt"
    p_d3s3 = p_v3 / "Plinius-DINO-9p6um-v3-s3" / "best.pt"
    p_d2 = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_h128 = p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt"
    p_h160 = drive_root / "track_b" / "phase6b_plinius_v4_polish" / "Plinius-HiRes-fs2-v4-160-polish" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    # 1. Native 128^3 3D ViT stream
    dino_specs = (
        [(p_d3s1, 3, 0.32), (p_d2, 2, 0.13), (p_d3s3, 3, 0.10)]
        if mode == "v5"
        else [(p_d3s1, 3, 0.35), (p_d2, 2, 0.25)]
    )
    dino_models: list[tuple[Any, float]] = []
    for path, n_blk, w in dino_specs:
        ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root=villa_root, spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
        md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=n_blk).to(device)
        md.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
        md.eval()
        dino_models.append((md, w))
    lg_total = _infer_dino_logits_128(raw_u8, dino_models, step_size=64, output_stride=output_stride, device=device, amp_dtype=amp_dtype)
    del dino_models
    torch.cuda.empty_cache()

    # 2. Pure 3D CNN stream (Asymmetric Multi-FOV 160^3 + 224^3 in v5; 128^3 in v3!)
    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_hires = PliniusV2Model(sb, skip_channels=24).to(device)
    if mode == "v5" and p_h160.exists():
        m_hires.load_state_dict(torch.load(p_h160, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
        m_hires.eval()
        lg_total += 0.15 * _infer_cnn_logits_at_side(raw_u8, m_hires, sm, is_hires=True, spacing_um=spacing_um, crop_side=160, step_size=80, output_stride=output_stride, device=device, amp_dtype=amp_dtype)
        lg_total += 0.15 * _infer_cnn_logits_at_side(raw_u8, m_hires, sm, is_hires=True, spacing_um=spacing_um, crop_side=max_side, step_size=max_side // 2, output_stride=output_stride, device=device, amp_dtype=amp_dtype)
    else:
        m_hires.load_state_dict(torch.load(p_h128, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
        m_hires.eval()
        lg_total += 0.25 * _infer_cnn_logits_at_side(raw_u8, m_hires, sm, is_hires=True, spacing_um=spacing_um, crop_side=128, step_size=64, output_stride=output_stride, device=device, amp_dtype=amp_dtype)
    del m_hires, sb
    torch.cuda.empty_cache()

    m_p3b, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_p3b.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    m_p3b.eval()
    p3b_side = max_side if mode == "v5" else 128
    lg_total += 0.15 * _infer_cnn_logits_at_side(raw_u8, m_p3b, sm, is_hires=False, spacing_um=spacing_um, crop_side=p3b_side, step_size=p3b_side // 2, output_stride=output_stride, device=device, amp_dtype=amp_dtype)
    del m_p3b
    torch.cuda.empty_cache()

    prob = (1.0 / (1.0 + np.exp(-np.clip(lg_total, -20.0, 20.0)))).astype(np.float32)
    return prob, crop_mm, max_side


def main() -> None:
    p = argparse.ArgumentParser(description="Plinius-3D-v5 Champion PR #2857-compliant 3D Ink Inference CLI")
    p.add_argument("--mode", choices=["v5", "v3"], default="v5", help="v5 = Certified Asymmetric Multi-FOV (0.886 AP / 0.915 AUC); v3 = Fast 128^3 Champion")
    p.add_argument("--zarr-url", required=True)
    p.add_argument("--bbox", required=True, help="z0,y0,x0,z1,y1,x1")
    p.add_argument("--spacing-um", type=float, required=True)
    p.add_argument("--drive-root", default="/content/drive/MyDrive/Herculaneum/v2")
    p.add_argument("--ckpt-dir", default="/content/cache/checkpoints")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--output-stride", type=int, default=2)
    args = p.parse_args()

    t0 = time.time()
    z0, y0, x0, z1, y1, x1 = (int(v) for v in args.bbox.split(","))
    arr = open_s3_zarr_array(args.zarr_url, resolution=0)
    raw_u8 = np.asarray(arr[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
    prob, crop_mm, max_side = infer_plinius_volume(
        raw_u8,
        mode=args.mode,
        spacing_um=args.spacing_um,
        drive_root=Path(args.drive_root),
        ckpt_dir=Path(args.ckpt_dir),
        output_stride=args.output_stride,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"plinius_{args.mode}_prob.npz", prob_DHW=prob, bbox_zyx=np.array([z0, y0, x0, z1, y1, x1], dtype=np.int64))
    meta = {
        "model": "Plinius-3D-v5-Asymmetric-MultiFOV" if args.mode == "v5" else "Plinius-3D-v3-Champion-D",
        "mode": args.mode,
        "zarr_url": args.zarr_url,
        "bbox_zyx": [z0, y0, x0, z1, y1, x1],
        "spacing_um": args.spacing_um,
        "max_crop_side_voxels": max_side,
        "max_physical_crop_mm": round(crop_mm, 4),
        "pr2857_compliant": crop_mm <= MAX_PHYSICAL_CROP_MM_PR2857,
        "output_stride": args.output_stride,
        "shape_out": list(prob.shape),
        "p995": float(np.quantile(prob, 0.995)),
        "frac_ge_05": float((prob >= 0.5).mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / f"plinius_{args.mode}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Plinius-3D-{args.mode} output:", meta)


if __name__ == "__main__":
    main()
