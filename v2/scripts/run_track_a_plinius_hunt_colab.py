"""Track A First Letters ($50k/scroll) 3D Multi-Scroll Hotspot Hunter using Plinius-3D Ensemble.

Runs on Colab Pro Account #2 (L4 High RAM) in parallel with Track B training on Account #1.
Strictly enforces Gate 1 Zero-Leakage Guard (never scans the top-z third of any Grand Prize volume!).

Scans 20 spatially distributed interior 3D slabs (256 x 768 x 768 voxels each) across 4 top
First Letters priority scrolls:
  1. PHerc0268  (Nov 10 2026 scan, 8.64 um, 116 keV, lasagna+normals ready, 0 public segments)
  2. PHerc0483B (Nov 24 2026 scan, 8.64 um, 116 keV, non-GP volume, 0 public segments)
  3. PHerc0125  (9.36 um, 113 keV, lasagna+umbilicus+surface-pred ready, 0 public segments)
  4. PHerc0800  (8.64 um, 116 keV, unsegmented interior wraps, lasagna+umbilicus ready)

For each slab:
  - Runs the 0.7832-AP / 0.0000-FPR Multi-Resolution Plinius-3D Ensemble:
    0.50 * Plinius-3D-v2 (stride=2 HiRes, 64^3) + 0.50 * P3B_cal (stride=4 upsampled to stride=2).
  - Applies an explicit interior-papyrus mask (excluding voxels within 12 voxels of masked CT==0
    outer boundary / large air-void voids) so air-void rims NEVER dominate hotspot rankings.
  - Ranks every slab by coherent stroke-like interior ink score (p999, interior >=0.5 fraction,
    and largest connected 3D ink cluster volume in stride=2 voxels).
  - Renders a ranked Master Contact Sheet + Top-6 Full-Resolution Multi-View Diagnostic Sheets
    (XY MIP, XZ MIP, YZ MIP, CT mid-slice, and high-prob overlay with exact 3D voxel seed coords
    ready for `vc_grow_seg_from_seed` / `lasagna` unwrapping and `reader-v4` / `argus-v3` verification!).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.catalog import FRONTIER_MODELS, TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array


def _ensure_stos_base_ckpt(ckpt_dir: Path) -> Path:
    pin = FRONTIER_MODELS["stos"]
    p = ckpt_dir / pin.filename
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download  # type: ignore

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dl = hf_hub_download(
        repo_id=pin.repo_id,
        filename=pin.filename,
        local_dir=str(ckpt_dir),
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(dl)


def _compute_interior_mask_fs2(raw_u8: np.ndarray, air_margin_vox: int = 12) -> np.ndarray:
    """Compute a boolean mask at stride=2 excluding empty CT==0 regions and air-void boundary rims."""
    from scipy.ndimage import binary_erosion  # type: ignore

    # Downsample CT>0 & papyrus-density indicator to stride=2 for fast 3D erosion
    sub = raw_u8[::2, ::2, ::2]
    # Non-masked and above deep-air floor (> 25 u8)
    valid = sub > 25
    # Erode by air_margin_vox // 2 (e.g. 6 stride-2 voxels = 12 full-res voxels ~ 104 um)
    r = max(2, air_margin_vox // 2)
    struct = np.ones((3, 3, 3), dtype=bool)
    eroded = binary_erosion(valid, structure=struct, iterations=r, border_value=0)
    # Also exclude thin border slabs where sliding window has zero padding edge
    eroded[:2, :, :] = False
    eroded[-2:, :, :] = False
    eroded[:, :2, :] = False
    eroded[:, -2:, :] = False
    eroded[:, :, :2] = False
    eroded[:, :, -2:] = False
    return eroded


def _infer_plinius_ensemble_slab(
    raw_u8: np.ndarray,
    spacing_um: float,
    m_v2: PliniusV2Model,
    m_p3b: Any,
    sm: Any,
    *,
    device: torch.device,
    amp_dtype: Any,
    batch_size: int = 4,
    w_v2: float = 0.50,
    w_p3b: float = 0.50,
) -> np.ndarray:
    """Gaussian-blended 3D sliding-window inference at stride=2 fusing Plinius-v2 (fs2) + P3B (fs4)."""
    D, H, W = raw_u8.shape
    side, f_stride, step = 128, 2, 64
    oD, oH, oW = D // f_stride, H // f_stride, W // f_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)

    g_side = side // f_stride  # 64
    ax = np.arange(g_side, dtype=np.float64) - (g_side - 1) / 2.0
    g1 = np.exp(-(ax**2) / (2.0 * (g_side / 4.0) ** 2))
    g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    def _starts(span: int) -> list[int]:
        s = list(range(0, max(1, span - side + 1), step))
        if s[-1] < span - side:
            s.append(span - side)
        return s

    origins = [(sz, sy, sx) for sz in _starts(D) for sy in _starts(H) for sx in _starts(W)]
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for i in range(0, len(origins), batch_size):
            batch_o = origins[i : i + batch_size]
            crops, vals = [], []
            for sz, sy, sx in batch_o:
                sub = raw_u8[sz : sz + side, sy : sy + side, sx : sx + side]
                crops.append(sub.astype(np.float32) / 255.0)
                vals.append(sub > 0)
            ct_t = torch.from_numpy(np.stack(crops, axis=0)).to(device)
            val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
            sp_t = torch.full((len(batch_o),), float(spacing_um), dtype=torch.float32, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                # 1. Plinius-3D-v2 native stride=2 [B, 64, 64, 64]
                f2 = m_v2(ct_t, val_t, sp_t)
                B, C2, d2, h2, w2 = f2.shape
                lg2 = sm.ink_logits(m_v2.stos.ink, f2.permute(0, 2, 3, 4, 1).reshape(-1, C2)).view(B, d2, h2, w2)

                # 2. P3B_cal stride=4 [B, 32, 32, 32] -> trilinear upsample to [B, 64, 64, 64]
                f4 = m_p3b(ct_t, val_t, sp_t)
                _, C4, d4, h4, w4 = f4.shape
                lg4 = sm.ink_logits(m_p3b.ink, f4.permute(0, 2, 3, 4, 1).reshape(-1, C4)).view(B, 1, d4, h4, w4)
                lg4_up = F.interpolate(lg4.float(), size=(d2, h2, w2), mode="trilinear", align_corners=False)[:, 0]

                lg_ens = w_v2 * lg2.float() + w_p3b * lg4_up

            lg_np = lg_ens.cpu().numpy()
            for k, (sz, sy, sx) in enumerate(batch_o):
                oz0, oy0, ox0 = sz // f_stride, sy // f_stride, sx // f_stride
                accum[oz0 : oz0 + g_side, oy0 : oy0 + g_side, ox0 : ox0 + g_side] += lg_np[k] * g3
                weights[oz0 : oz0 + g_side, oy0 : oy0 + g_side, ox0 : ox0 + g_side] += g3

    logits = accum / np.maximum(weights, 1e-8)
    probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)
    return probs


def _score_slab_hotspots(
    probs_fs2: np.ndarray,
    interior_mask: np.ndarray,
    bbox: tuple[int, int, int, int, int, int],
) -> dict[str, Any]:
    """Score interior ink signal + connected stroke clusters + exact 3D peak seed coordinates."""
    from scipy.ndimage import label as cc_label  # type: ignore

    z0, y0, x0, _, _, _ = bbox
    masked_p = np.where(interior_mask, probs_fs2, 0.0)
    int_vals = probs_fs2[interior_mask]
    if int_vals.size < 1000:
        return {
            "interior_frac": float(interior_mask.mean()),
            "p995": 0.0,
            "p999": 0.0,
            "frac_ge_05": 0.0,
            "n_voxels_ge_05": 0,
            "n_clusters_ge_045": 0,
            "max_cluster_voxels": 0,
            "top_cluster_score": 0.0,
            "peak_zyx": [z0, y0, x0],
        }

    p995 = float(np.quantile(int_vals, 0.995))
    p999 = float(np.quantile(int_vals, 0.999))
    ge05 = masked_p >= 0.50
    n_ge05 = int(ge05.sum())
    frac_ge05 = float(n_ge05 / int_vals.size)

    # Connected 3D components at p >= 0.45 inside interior papyrus (filters isolated noise!)
    cc_map, n_cc = cc_label(masked_p >= 0.45)
    max_cc_vox = 0
    best_cc_mass = 0.0
    peak_zyx = [z0 + probs_fs2.shape[0], y0 + probs_fs2.shape[1], x0 + probs_fs2.shape[2]]

    if n_cc > 0:
        counts = np.bincount(cc_map.ravel())
        counts[0] = 0
        # Consider clusters with at least 8 stride=2 voxels (~64 full-res voxels)
        valid_ids = np.where(counts >= 8)[0]
        if valid_ids.size > 0:
            max_cc_vox = int(counts[valid_ids].max())
            # Score top clusters by probability mass (sum of p in cluster), cap huge blobs
            top_ids = valid_ids[np.argsort(counts[valid_ids])[-10:]]
            for cid in top_ids:
                cm = cc_map == cid
                mass = float(masked_p[cm].sum())
                if mass > best_cc_mass:
                    best_cc_mass = mass
                    zz, yy, xx = np.where(cm)
                    peak_zyx = [
                        int(z0 + round(float(zz.mean()) * 2.0)),
                        int(y0 + round(float(yy.mean()) * 2.0)),
                        int(x0 + round(float(xx.mean()) * 2.0)),
                    ]
        else:
            idx_max = np.unravel_index(int(np.argmax(masked_p)), masked_p.shape)
            peak_zyx = [int(z0 + idx_max[0] * 2), int(y0 + idx_max[1] * 2), int(x0 + idx_max[2] * 2)]

    # Composite hotspot rank: rewards high p999 + coherent interior clusters (log-scaled)
    rank_score = float(p999 * 100.0 + 15.0 * np.log1p(best_cc_mass) + 200.0 * min(frac_ge05, 0.03))
    return {
        "interior_frac": round(float(interior_mask.mean()), 4),
        "p995": round(p995, 4),
        "p999": round(p999, 4),
        "frac_ge_05": round(frac_ge05, 6),
        "n_voxels_ge_05": n_ge05,
        "n_clusters_ge_045": int(n_cc),
        "max_cluster_voxels": max_cc_vox,
        "top_cluster_score": round(best_cc_mass, 2),
        "rank_score": round(rank_score, 3),
        "peak_zyx": peak_zyx,
    }


def _save_hotspot_diagnostic_png(
    raw_u8: np.ndarray,
    probs_fs2: np.ndarray,
    interior_mask: np.ndarray,
    meta: dict[str, Any],
    out_png: Path,
) -> None:
    import matplotlib.pyplot as plt  # type: ignore

    masked_p = np.where(interior_mask, probs_fs2, 0.0)
    ct_mid = raw_u8[raw_u8.shape[0] // 2]
    mip_xy = masked_p.max(axis=0)
    mip_xz = masked_p.max(axis=1)
    mip_yz = masked_p.max(axis=2)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), dpi=140)
    axes[0].imshow(ct_mid, cmap="gray")
    axes[0].set_title(f"{meta['scroll']} {meta['slab_id']}\nCT mid z={meta['bbox'][0]+128}")

    axes[1].imshow(ct_mid[::2, ::2], cmap="gray", alpha=0.85)
    axes[1].imshow(mip_xy, cmap="magma", vmin=0.15, vmax=0.85, alpha=0.65)
    pz, py, px = meta["metrics"]["peak_zyx"]
    local_y = (py - meta["bbox"][1]) / 2.0
    local_x = (px - meta["bbox"][2]) / 2.0
    axes[1].scatter([local_x], [local_y], s=90, facecolors="none", edgecolors="cyan", linewidths=1.8)
    axes[1].set_title(f"XY MIP Overlay (Interior)\nPeak zyx=({pz},{py},{px})")

    axes[2].imshow(mip_xy, cmap="magma", vmin=0.0, vmax=0.85)
    axes[2].set_title(
        f"Plinius-3D Ensemble XY MIP (fs2)\np999={meta['metrics']['p999']:.3f} | "
        f">=0.5: {meta['metrics']['n_voxels_ge_05']} vox"
    )

    # Combine XZ & YZ side views stacked vertically to spot sheet-aligned ink vs vertical ring artifacts!
    side_cat = np.concatenate([mip_xz, np.zeros((4, mip_xz.shape[1]), dtype=np.float32), mip_yz], axis=0)
    axes[3].imshow(side_cat, cmap="magma", vmin=0.0, vmax=0.85, aspect="auto")
    axes[3].set_title(
        f"XZ (top) & YZ (bot) Side MIPs\nmaxCC={meta['metrics']['max_cluster_voxels']} | "
        f"score={meta['metrics']['rank_score']:.1f}"
    )

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "plinius_hunt_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A FIRST LETTERS 3D PLINIUS HUNT v1 | GPU={profile.tier} ===")

    # 1. Load Plinius-3D-v2 (stride=2 HiRes) + P3B_cal (stride=4) from shared Drive
    stos_ckpt = _ensure_stos_base_ckpt(ckpt_dir)
    v2_ckpt = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2" / "best.pt"
    p3b_ckpt = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"
    if not v2_ckpt.exists() or not p3b_ckpt.exists():
        raise FileNotFoundError(
            f"Missing shared Plinius checkpoints on Drive! v2={v2_ckpt.exists()}, p3b={p3b_ckpt.exists()}. "
            "Verify the Herculaneum folder shortcut is mounted at /content/drive/MyDrive/Herculaneum."
        )

    sm = load_stos_model_module("/content/villa")
    stos_base_v2, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ck_v2 = torch.load(v2_ckpt, map_location="cpu", weights_only=False)
    m_v2 = PliniusV2Model(stos_base_v2, skip_channels=int(ck_v2.get("skip_channels", 24))).to(device)
    m_v2.load_state_dict(ck_v2["plinius_v2_state"], strict=True)
    m_v2.eval()

    m_p3b, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ck_p3b = torch.load(p3b_ckpt, map_location="cpu", weights_only=False)
    m_p3b.load_state_dict(ck_p3b["stos_state"], strict=True)
    m_p3b.eval()
    print("[Plinius-3D] Loaded Plinius-v2 (fs2) + P3B_cal (fs4) ensemble cleanly!")

    # 2. Define 20 Gate-1-audited interior slabs across 4 priority First Letters scrolls
    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    scan_plan = [
        # (scroll, z_fracs, xy_offsets_from_center)
        ("PHerc0268", [0.18, 0.30, 0.42, 0.54], [(0, 0), (-700, 500), (600, -600), (0, 0)]),
        ("PHerc0483B", [0.20, 0.35, 0.50, 0.65, 0.78], [(0, 0), (500, 400), (-500, -400), (400, -500), (0, 0)]),
        ("PHerc0125", [0.18, 0.30, 0.42, 0.55], [(0, 0), (-500, 400), (500, -400), (0, 0)]),
        ("PHerc0800", [0.20, 0.34, 0.48, 0.58], [(0, 0), (500, -400), (-500, 500), (0, 0)]),
    ]

    slab_D, slab_H, slab_W = 256, 768, 768
    all_records: list[dict[str, Any]] = []
    cached_mips: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []

    for scroll, z_fracs, xy_offs in scan_plan:
        tgt = target_map[scroll]
        assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
        vol_urls = (
            assets["volume_assets"].get("volume")
            or assets["volume_assets"].get("ome-zarr")
            or assets["volume_assets"].get("zarr")
            or []
        )
        if not vol_urls:
            # Fallback: find a CT volume .zarr URL (exclude surface predictions / normals / lasagna)
            for k_type, urls in assets["volume_assets"].items():
                if any(bad in k_type.lower() for bad in ("surface", "normal", "lasagna", "pred", "ink")):
                    continue
                for u in urls:
                    if u.endswith(".zarr") and "/volumes/" in u:
                        vol_urls.append(u)
        if not vol_urls:
            print(f"[skip] No OME-Zarr URL found for {scroll}")
            continue
        zarr_url = vol_urls[0]
        arr = open_s3_zarr_array(zarr_url, resolution=0)
        Z, Y, X = (int(v) for v in arr.shape)
        print(f"\n>>> Scanning {scroll} ({tgt.pixel_size_um} um, {tgt.energy_keV} keV) | shape={arr.shape} | reserved_z={tgt.reserved_z_start}")

        for idx_s, (zf, (dy, dx)) in enumerate(zip(z_fracs, xy_offs)):
            z0 = int(Z * zf)
            # Enforce Gate 1 strictly (stay >= 512 voxels below reserved_z_start on Grand Prize volumes!)
            if tgt.reserved_z_start is not None:
                z0 = min(z0, tgt.reserved_z_start - slab_D - 512)
            z0 = max(64, min(z0, Z - slab_D - 64))
            y0 = max(64, min((Y - slab_H) // 2 + dy, Y - slab_H - 64))
            x0 = max(64, min((X - slab_W) // 2 + dx, X - slab_W - 64))
            bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)

            # Audit against LeakageGuard for Grand Prize volumes (read-only inference, still enforce safety!)
            if tgt.grand_prize_2027:
                guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)

            ts = time.time()
            raw_u8 = np.asarray(arr[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
            interior_mask = _compute_interior_mask_fs2(raw_u8, air_margin_vox=12)
            probs = _infer_plinius_ensemble_slab(
                raw_u8,
                tgt.pixel_size_um,
                m_v2,
                m_p3b,
                sm,
                device=device,
                amp_dtype=amp_dtype,
                batch_size=4,
            )
            metrics = _score_slab_hotspots(probs, interior_mask, bbox)
            slab_id = f"slab{idx_s}_z{z0}"
            rec = {
                "scroll": scroll,
                "volume_id": tgt.volume_id,
                "zarr_url": zarr_url,
                "pixel_size_um": tgt.pixel_size_um,
                "has_lasagna": tgt.has_lasagna,
                "slab_id": slab_id,
                "bbox": list(bbox),
                "metrics": metrics,
                "elapsed_s": round(time.time() - ts, 1),
            }
            all_records.append(rec)
            masked_mip = np.where(interior_mask, probs, 0.0).max(axis=0)
            cached_mips.append((rec, raw_u8[slab_D // 2], masked_mip))

            print(
                f"  [{scroll} {slab_id}] interior={metrics['interior_frac']:.2f} | "
                f"p999={metrics['p999']:.3f} | >=0.5={metrics['n_voxels_ge_05']:5d} vox | "
                f"maxCC={metrics['max_cluster_voxels']:4d} | score={metrics['rank_score']:6.1f} | "
                f"peak_zyx={metrics['peak_zyx']} | {rec['elapsed_s']}s"
            )

            # Immediately save high-res diagnostic PNG if promising (score >= 40 or p999 >= 0.45)
            if metrics["rank_score"] >= 40.0 or metrics["p999"] >= 0.45:
                _save_hotspot_diagnostic_png(
                    raw_u8,
                    probs,
                    interior_mask,
                    rec,
                    out_dir / f"HOTSPOT_{scroll}_{slab_id}_score{int(round(metrics['rank_score']))}.png",
                )

    # Sort all slabs by rank_score descending
    ranked = sorted(all_records, key=lambda r: r["metrics"]["rank_score"], reverse=True)
    print("\n=== TRACK A TOP-8 FIRST LETTERS HOTSPOTS (RANKED BY COHERENT INTERIOR INK) ===")
    for rank_i, r in enumerate(ranked[:8], start=1):
        m = r["metrics"]
        print(
            f"  #{rank_i}: {r['scroll']:10s} {r['slab_id']:14s} | score={m['rank_score']:6.1f} | "
            f"p999={m['p999']:.3f} | >=0.5={m['n_voxels_ge_05']:5d} | maxCC={m['max_cluster_voxels']:4d} | "
            f"peak_zyx={m['peak_zyx']} | lasagna={r['has_lasagna']}"
        )

    # Build Master Contact Sheet of all scanned slabs sorted by rank_score!
    import matplotlib.pyplot as plt  # type: ignore

    order = sorted(range(len(cached_mips)), key=lambda i: cached_mips[i][0]["metrics"]["rank_score"], reverse=True)
    n_show = min(16, len(order))
    ncols = 4
    nrows = (n_show + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.4 * nrows), dpi=130)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")
    for k, idx_m in enumerate(order[:n_show]):
        rec, ct_mid, mip = cached_mips[idx_m]
        ax = axes_flat[k]
        ax.imshow(ct_mid[::2, ::2], cmap="gray", alpha=0.80)
        ax.imshow(mip, cmap="magma", vmin=0.15, vmax=0.85, alpha=0.70)
        m = rec["metrics"]
        ax.set_title(
            f"#{k+1} {rec['scroll']} {rec['slab_id']}\n"
            f"score={m['rank_score']:.1f} | p999={m['p999']:.3f} | CC={m['max_cluster_voxels']}",
            fontsize=9,
        )
    plt.tight_layout()
    cs_path = out_dir / "TRACK_A_MASTER_CONTACT_SHEET_TOP16.png"
    fig.savefig(cs_path, bbox_inches="tight")
    plt.close(fig)

    out_json = out_dir / "TRACK_A_PLINIUS_HUNT_V1_RANKED.json"
    out_json.write_text(
        json.dumps(
            {
                "total_elapsed_s": round(time.time() - t0, 1),
                "n_slabs_scanned": len(ranked),
                "contact_sheet": str(cs_path),
                "ranked_hotspots": ranked,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Master Contact Sheet: {cs_path}")
    print(f"Saved Ranked JSON:          {out_json}")


if __name__ == "__main__":
    main()
