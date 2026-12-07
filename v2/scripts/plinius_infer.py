"""Standalone Reproducible 3D Inference CLI for Plinius-3D-v3 Champion (10 Jan 2027 $150k 3D Ink Prize).

One-command PR #2857-compliant (<= 2.5 mm crop) Gaussian-blended 3D volumetric inference directly
on raw OME-Zarr CT slabs (no surface mesh required!):

Example:
    python v2/scripts/plinius_infer.py \\
      --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr \\
      --bbox 2970,3787,3787,3226,4555,4555 \\
      --spacing-um 8.64 \\
      --drive-root /content/drive/MyDrive/Herculaneum/v2 \\
      --out-dir /content/plinius_out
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


def infer_plinius_v3_volume(
    raw_u8: np.ndarray,
    *,
    spacing_um: float,
    drive_root: Path,
    ckpt_dir: Path,
    villa_root: str = "/content/villa",
    output_stride: int = 2,
    crop_side: int = 128,
    step_size: int = 64,
    include_dino: bool = True,
) -> np.ndarray:
    """Run PR #2857-compliant Gaussian-blended 3D inference with Plinius-3D-v3 Champion."""
    # Enforce PR #2857 physical crop limit <= 2.5 mm!
    manifest = PliniusV3Manifest(crop_side_voxels=crop_side, max_voxel_spacing_um=spacing_um)
    crop_mm = manifest.assert_pr2857_compliant(spacing_um)
    print(f"[Plinius-3D-v3] PR #2857 compliance PASS: {crop_side}^3 @ {spacing_um:.3f} um = {crop_mm:.3f} mm <= {MAX_PHYSICAL_CROP_MM_PR2857:.2f} mm")

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"

    stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
    sm = load_stos_model_module(villa_root)

    # Load Champion-D members: HiRes-v3-s1 (0.25) + P3B-fs4 (0.15) + DINO-v3-s1 (0.35) + DINO-v2 (0.25)
    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    p_hires = p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"
    p_d3 = p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt"
    p_d2 = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"

    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_hires = PliniusV2Model(sb, skip_channels=24).to(device)
    m_hires.load_state_dict(torch.load(p_hires, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    m_hires.eval()

    m_p3b, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_p3b.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    m_p3b.eval()

    m_d3 = m_d2 = None
    if include_dino:
        from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore

        dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
        ld3 = load_dinovol_backbone(dino_ckpt, device=device, villa_root=villa_root, freeze=True, load_dense_head=True)
        m_d3 = PliniusDino9p6V2Model(ld3, unfreeze_last_blocks=3).to(device)
        m_d3.load_state_dict(torch.load(p_d3, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
        m_d3.eval()

        ld2 = load_dinovol_backbone(dino_ckpt, device=device, villa_root=villa_root, freeze=True, load_dense_head=True)
        m_d2 = PliniusDino9p6V2Model(ld2, unfreeze_last_blocks=2).to(device)
        m_d2.load_state_dict(torch.load(p_d2, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
        m_d2.eval()

    D, H, W = raw_u8.shape
    oD, oH, oW = D // output_stride, H // output_stride, W // output_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)

    g_side = crop_side // output_stride
    ax = np.arange(g_side, dtype=np.float64) - (g_side - 1) / 2.0
    g1 = np.exp(-(ax**2) / (2.0 * (g_side / 4.0) ** 2))
    g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    # Dense stride=4 query grid inside each 128^3 crop for 3D ViT (32^3 = 32,768 points, upsampled to 64^3)
    q_ax = (np.arange(crop_side // 4, dtype=np.float32) + 0.5) * 4.0
    qz, qy, qx = np.meshgrid(q_ax, q_ax, q_ax, indexing="ij")
    q_pts_t = torch.from_numpy(np.stack([qz.ravel(), qy.ravel(), qx.ravel()], axis=1)).to(device)

    def _starts(span: int) -> list[int]:
        s = list(range(0, max(1, span - crop_side + 1), step_size))
        if s[-1] < span - crop_side:
            s.append(span - crop_side)
        return s

    origins = [(sz, sy, sx) for sz in _starts(D) for sy in _starts(H) for sx in _starts(W)]
    with torch.no_grad():
        for sz, sy, sx in origins:
            sub = raw_u8[sz : sz + crop_side, sy : sy + crop_side, sx : sx + crop_side]
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(device)
            sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                f2 = m_hires(ct_t, val_t, sp_t)
                _, C2, d2, h2, w2 = f2.shape
                lg_h = sm.ink_logits(m_hires.stos.ink, f2.permute(0, 2, 3, 4, 1).reshape(-1, C2)).view(1, 1, d2, h2, w2).float()
                if (d2, h2, w2) != (g_side, g_side, g_side):
                    lg_h = F.interpolate(lg_h, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)

                f4 = m_p3b(ct_t, val_t, sp_t)
                _, C4, d4, h4, w4 = f4.shape
                lg_p = sm.ink_logits(m_p3b.ink, f4.permute(0, 2, 3, 4, 1).reshape(-1, C4)).view(1, 1, d4, h4, w4).float()
                lg_p = F.interpolate(lg_p, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)

                if include_dino and m_d3 is not None and m_d2 is not None:
                    g4 = crop_side // 4
                    lg_d3 = m_d3.forward_ink(ct_t, [q_pts_t]).float().view(1, 1, g4, g4, g4)
                    lg_d3 = F.interpolate(lg_d3, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)
                    lg_d2 = m_d2.forward_ink(ct_t, [q_pts_t]).float().view(1, 1, g4, g4, g4)
                    lg_d2 = F.interpolate(lg_d2, size=(g_side, g_side, g_side), mode="trilinear", align_corners=False)
                    lg_ens = 0.35 * lg_d3 + 0.25 * lg_d2 + 0.25 * lg_h + 0.15 * lg_p
                else:
                    lg_ens = 0.625 * lg_h + 0.375 * lg_p

            lg_np = lg_ens[0, 0].cpu().numpy()
            oz0, oy0, ox0 = sz // output_stride, sy // output_stride, sx // output_stride
            accum[oz0 : oz0 + g_side, oy0 : oy0 + g_side, ox0 : ox0 + g_side] += lg_np * g3
            weights[oz0 : oz0 + g_side, oy0 : oy0 + g_side, ox0 : ox0 + g_side] += g3

    logits = accum / np.maximum(weights, 1e-8)
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Plinius-3D-v3 Champion PR #2857-compliant 3D Ink Inference CLI")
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
    prob = infer_plinius_v3_volume(
        raw_u8,
        spacing_um=args.spacing_um,
        drive_root=Path(args.drive_root),
        ckpt_dir=Path(args.ckpt_dir),
        output_stride=args.output_stride,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "plinius_v3_prob.npz", prob_DHW=prob, bbox_zyx=np.array([z0, y0, x0, z1, y1, x1], dtype=np.int64))
    meta = {
        "model": "Plinius-3D-v3-Champion-D",
        "zarr_url": args.zarr_url,
        "bbox_zyx": [z0, y0, x0, z1, y1, x1],
        "spacing_um": args.spacing_um,
        "output_stride": args.output_stride,
        "shape_out": list(prob.shape),
        "p995": float(np.quantile(prob, 0.995)),
        "frac_ge_05": float((prob >= 0.5).mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "plinius_v3_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved Plinius-3D-v3 output:", meta)


if __name__ == "__main__":
    main()
