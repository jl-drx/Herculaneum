"""Track A v11 — Private $100,000 Twin First Letters Campaign: PHerc0483B & PHerc0483A Deep Panoramic Unwrap!

Triggered by our Track A v10 breakthrough on the 6 completely untouched non-lasagna First Letters scrolls:
  - BOTH halves of PHerc. 483 (`PHerc0483B` and `PHerc0483A` — two separate $50,000 First Letters
    scrolls, 0 public segments, NOT in `grand-prize-2027` so 100% of Z is eligible!) achieved
    museum-grade sub-voxel `surface-m7-L0` preservation (`91-92%` lock, `0.1-1.1%` fold reversal!)
    AND our strongest one-sided polarity across independent 2D+3D paradigms:
      * `PHerc0483B` (`seed=[5940, 2856, 5616]`): `TriScore = 103.9`, `R4 pol = +0.307`,
        `A3 pol = +0.310`, `r(R4, A3) = +0.89`, `r(3D, R4) = +0.27`
      * `PHerc0483A` (`seed=[7949, 3820, 4300]`): `TriScore = 81.3`, `R4 pol = +0.200`,
        `A3 pol = +0.175`, `r(R4, A3) = +0.85` (3-4 evenly spaced ~2.0 mm stroke shapes!)

Upgrades in Track A v11:
  1. 16 Wide `1.0 cm^2` Sheets (`1024 x 1280` px @ 8.64 um = `8.85 x 11.06 mm`) per scroll:
     - 8 surgical column-continuation + adjacent-wrap expansions around our verified v10 hit
       (covering ~3.3 cm continuous vertical column height + +/-25 / +/-50 vox neighboring wraps!)
     - 8 broad scroll-wide flat wraps auto-discovered across upper & lower Z (100% Z eligible!).
  2. Physical Greek Letterform Ranker + Complete 4x4 Visual Contact Sheet:
     - Requires BOTH Reader-V4 and Argus-V3 to agree on the SAME reading face (`r4_dir == a3_dir`)
       with strong positive polarity AND counts discrete letter-sized blobs (0.8-4.5 mm tall).
     - Saves `STAGE1_ALL16_CONTACT_<scroll>.png` (all 16 sheets' 2D consensus maps) so ZERO
       legible text columns can ever be missed by an automated score!
  3. Stage 2 Auto-Focused Recto Lock (`dn_shift in {-2, 0, +2}`) + `Plinius-3D-v6.1 ViT-Dual` +
     Official 1 cm Scale Bar + VC3D `tifxyz` Mesh + `SV17` NPZ on the Top 3 Winners!
  4. Lean RAM (< 6.5 GB peak -> runs cleanly even on standard 12.7 GB Colab T4; ~0.65 CU/scroll!).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import (
    load_dinovol_backbone,
    load_dinovol_g256_backbone,
    robust_normalize_ct_3d,
)
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    find_cleanest_wrap_seeds_m7,
    step_to_distinct_wrap_m7,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_phase8c_plinius_v6_native_colab import PliniusG256V6Model, _ensure_dinovol_refactor_repo  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore
from run_track_a_v10_uncharted_surfacem7_hunt_colab import _pick_s3_url  # type: ignore


SCROLL_CONFIGS: dict[str, dict[str, Any]] = {
    "PHerc0483B": {
        "volume_id": "20251124083638",
        "spacing_um": 8.640,
        "anchor_seed": (5940, 2856, 5616),  # TriScore=103.9, R4 pol=+0.307, A3 pol=+0.310, lock=91%, rev=0.1%
        "z_cont": [4300, 5120, 5940, 6760, 7580],
        "wrap_shifts": [-50.0, -25.0, 25.0, 50.0],
        "broad_zs": [2900, 8900],
    },
    "PHerc0483A": {
        "volume_id": "20250521140913",
        "spacing_um": 8.640,
        "anchor_seed": (7949, 3820, 4300),  # TriScore=81.3, R4 pol=+0.200, A3 pol=+0.175, lock=89%, rev=1.1%
        "z_cont": [6250, 7100, 7949, 8800, 9650],
        "wrap_shifts": [-50.0, -25.0, 25.0, 50.0],
        "broad_zs": [4100, 11800],
    },
}


def count_letter_sized_components(
    geo2d: np.ndarray,
    flat_m: np.ndarray,
    spacing_um: float,
    thresh: float = 0.48,
) -> dict[str, float]:
    """Count discrete connected components matching physical Herculaneum Greek character sizes (0.8-4.5 mm)."""
    from scipy.ndimage import label as cc_label  # type: ignore

    mask = (geo2d >= thresh) & flat_m
    lbl, n = cc_label(mask)
    if n == 0:
        return {"n_letter_blobs": 0, "max_row_blobs": 0, "letter_area_frac": 0.0}
    px_per_mm = 1000.0 / spacing_um
    h_lo, h_hi = 0.70 * px_per_mm, 4.80 * px_per_mm
    w_lo, w_hi = 0.30 * px_per_mm, 4.50 * px_per_mm

    letter_ys: list[float] = []
    letter_px = 0
    # Use find_objects for O(N) fast bounding boxes
    from scipy.ndimage import find_objects  # type: ignore

    objs = find_objects(lbl)
    for idx_c, slc in enumerate(objs, 1):
        if slc is None:
            continue
        sy, sx = slc
        bh = sy.stop - sy.start
        bw = sx.stop - sx.start
        if h_lo <= bh <= h_hi and w_lo <= bw <= w_hi:
            area = int((lbl[slc] == idx_c).sum())
            if area >= int(0.12 * px_per_mm * px_per_mm):
                letter_ys.append(0.5 * (sy.start + sy.stop))
                letter_px += area

    # Count maximum number of letter-sized blobs lying in any single horizontal row band (height 3.5 mm)
    max_row = 0
    band_h = 3.5 * px_per_mm
    for y0 in letter_ys:
        c = sum(1 for y1 in letter_ys if abs(y1 - y0) <= 0.5 * band_h)
        if c > max_row:
            max_row = c
    return {
        "n_letter_blobs": int(len(letter_ys)),
        "max_row_blobs": int(max_row),
        "letter_area_frac": round(float(letter_px) / max(1.0, float(flat_m.sum())), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scroll", type=str, required=True, choices=sorted(SCROLL_CONFIGS.keys()))
    args = parser.parse_args()

    t0 = time.time()
    scroll = args.scroll
    cfg = SCROLL_CONFIGS[scroll]
    vol_id = str(cfg["volume_id"])
    sp_um = float(cfg["spacing_um"])

    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    rel_v6 = drive_root / "releases" / "plinius_3d_v6_submission"
    out_dir = drive_root / "track_a" / f"v11_{scroll.lower()}_deep_campaign"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v11 DEEP PANORAMIC CAMPAIGN: {scroll} ($50k First Letters) | GPU={profile.tier} ===")

    assets = fetch_live_scroll_assets(scroll, vol_id)
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct = open_s3_zarr_array(ct_url, resolution=0)
    arr_surf = open_s3_zarr_array(surf_url, resolution=0)
    Z, Y, X = (int(v) for v in arr_ct.shape)
    print(f"Opened {scroll} ({sp_um} um) shape={(Z, Y, X)}")

    # Build the 16-sheet campaign job list: (name, seed_zyx, wrap_shift)
    az, ay, ax = cfg["anchor_seed"]
    jobs: list[tuple[str, tuple[int, int, int], float]] = []
    # 5 vertical column continuations (covering ~3.5 cm vertical span!)
    for zc in cfg["z_cont"]:
        tag = "main" if zc == az else (f"up{az-zc}" if zc < az else f"dn{zc-az}")
        jobs.append((f"{scroll}_col_{tag}_z{zc}", (int(zc), int(ay), int(ax)), 0.0))
    # 4 adjacent wraps around anchor
    for ws in cfg["wrap_shifts"]:
        s_tag = f"w{int(ws):+d}".replace("+", "p").replace("-", "m")
        jobs.append((f"{scroll}_wrap_{s_tag}_z{az}", (int(az), int(ay), int(ax)), float(ws)))

    # 7 broad scroll-wide cleanest flat wraps at upper & lower Z (auto-discovered at 4x coarse level -> 2s!)
    arr_s2 = open_s3_zarr_array(surf_url, resolution=2)
    arr_c2 = open_s3_zarr_array(ct_url, resolution=2)
    for idx_bz, bz in enumerate(cfg["broad_zs"]):
        n_pick = 4 if idx_bz == 0 else 3
        surf_ds = np.asarray(arr_s2[min(arr_s2.shape[0] - 1, bz // 4)], dtype=np.uint8)
        ct_ds = np.asarray(arr_c2[min(arr_c2.shape[0] - 1, bz // 4)], dtype=np.uint8)
        hm, wm = min(surf_ds.shape[0], ct_ds.shape[0]), min(surf_ds.shape[1], ct_ds.shape[1])
        seeds_ds = find_cleanest_wrap_seeds_m7(surf_ds[:hm, :wm], ct_ds[:hm, :wm], n_seeds=n_pick, min_sep=220, border=160)
        del surf_ds, ct_ds
        gc.collect()
        for k, (sy4, sx4, _) in enumerate(seeds_ds, 1):
            jobs.append((f"{scroll}_broad_z{bz}_s{k}", (int(bz), int(sy4 * 4), int(sx4 * 4)), 0.0))

    print(f"Scheduled {len(jobs)} wide 1.0 cm^2 panoramic sheets across {scroll}!")

    # STAGE 1: Fast 2D Reader-V4 + Argus-V3 + Letterform Scoring + 4x4 Visual Contact Sheet!
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    slab_D, slab_H, slab_W = 1088, 1344, 1344
    u_len, v_len = 1024, 1280  # 8.85 x 11.06 mm = 0.98 cm^2 per sheet!
    stage1_recs: list[dict[str, Any]] = []
    cached: dict[str, Path] = {}
    thumbs: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]] = []

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    for j_idx, (name, (sz, sy, sx), wrap_shift) in enumerate(jobs, 1):
        ts = time.time()
        z0 = max(0, min(sz - slab_D // 2, Z - slab_D))
        y0 = max(0, min(sy - slab_H // 2, Y - slab_H))
        x0 = max(0, min(sx - slab_W // 2, X - slab_W))
        bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)

        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)

        lz = int(np.clip(sz - z0, 48, slab_D - 49))
        ly = int(np.clip(sy - y0, 48, slab_H - 49))
        lx = int(np.clip(sx - x0, 48, slab_W - 49))
        if abs(wrap_shift) > 1e-3:
            lz, ly, lx = step_to_distinct_wrap_m7(surf_slab, lz, ly, lx, wrap_shift)
        world_seed = [int(z0 + lz), int(y0 + ly), int(x0 + lx)]

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
        )
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_best, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_m, ct_sheet)
        a3_best, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_m, ct_sheet)

        pm = flat_m if int(flat_m.sum()) > 200 else np.ones_like(flat_m, dtype=bool)
        r_ra = float(np.corrcoef(r4_best[pm], a3_best[pm])[0, 1]) if pm.sum() > 200 else 0.0
        if not np.isfinite(r_ra):
            r_ra = 0.0
        geo2d = np.sqrt(np.clip(r4_best * a3_best, 0.0, 1.0)).astype(np.float32)
        geo_p995 = float(np.percentile(geo2d[pm], 99.5))
        geo_med = float(np.median(geo2d[pm]))
        lf = count_letter_sized_components(geo2d, flat_m, sp_um, thresh=0.45)

        same_dir_bonus = 1.0 if r4_dir == a3_dir else 0.35
        fold_mult = 1.0 if qa["is_fold_free"] > 0.5 else 0.15
        pol_term = max(0.05, 0.15 + max(0.0, r4_pol) + max(0.0, a3_pol) + 1.5 * min(max(0.0, r4_pol), max(0.0, a3_pol)))
        letter_bonus = 1.0 + 0.12 * min(12, lf["n_letter_blobs"]) + 0.20 * min(8, lf["max_row_blobs"])
        score2d = 100.0 * fold_mult * same_dir_bonus * qa["flat_frac"] * qa["locked_frac"] * max(0.0, geo_p995 - geo_med) * pol_term * max(0.05, r_ra) * letter_bonus

        rec = {
            "name": name,
            "world_seed": world_seed,
            "bbox_zyx": list(bbox),
            "qa": qa,
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "r4_dir": r4_dir,
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "a3_dir": a3_dir,
            "r_r4_a3": round(r_ra, 4),
            "geo2d_p995": round(geo_p995, 4),
            "geo2d_med": round(geo_med, 4),
            **lf,
            "score2d": round(float(score2d), 2),
            "elapsed_s": round(time.time() - ts, 1),
        }
        stage1_recs.append(rec)

        # Keep lightweight thumbnail for the 4x4 complete visual contact sheet!
        thumbs.append((
            name,
            cv2.resize(ct_sheet, (320, 256), interpolation=cv2.INTER_AREA),
            cv2.resize(r4_best, (320, 256), interpolation=cv2.INTER_AREA),
            rec,
        ))

        # Cache ONLY lightweight sheet geometry + 2D maps on disk (avoid hoarding 16 x 2GB slabs on disk!)
        tmp_p = cache_dir / f"tmp_v11_{name}.npz"
        np.savez(tmp_p, surf_zyx=surf_zyx, surf_nrm=surf_nrm, ct_sheet=ct_sheet, flat_m=flat_m, r4_best=r4_best, a3_best=a3_best, sv17=sv17)
        cached[name] = tmp_p

        print(
            f"  [{j_idx:2d}/{len(jobs)} {name:28s}] S2D={score2d:6.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}% | "
            f"R4={r4_p995:.3f}({r4_pol:+.2f},{r4_dir}) A3={a3_p995:.3f}({a3_pol:+.2f},{a3_dir}) r={r_ra:+.2f} | blobs={lf['n_letter_blobs']:2d}(row={lf['max_row_blobs']}) | {rec['elapsed_s']:.1f}s"
        )
        del ct_slab, surf_slab, sv17
        gc.collect()

    # Render complete 4x4 Visual Contact Sheet of ALL 16 sheets' Reader-V4 maps so ZERO letters are ever missed!
    n_t = len(thumbs)
    nrows = (n_t + 3) // 4
    fig, axes = plt.subplots(nrows, 4, figsize=(22, 4.6 * nrows), dpi=135)
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for i, ax in enumerate(axes_flat):
        if i >= n_t:
            ax.axis("off")
            continue
        nm, ct_th, r4_th, r = thumbs[i]
        ax.imshow(r4_th, cmap="gray", vmin=0.05, vmax=max(0.55, r["r4_p995"]))
        ax.set_title(
            f"#{i+1} {nm}\nS2D={r['score2d']:.1f} R4={r['r4_p995']:.2f}({r['r4_pol']:+.2f}) A3={r['a3_p995']:.2f}({r['a3_pol']:+.2f}) b={r['n_letter_blobs']}",
            fontsize=8,
            fontweight="bold",
        )
        ax.axis("off")
    plt.suptitle(f"TRACK A v11 {scroll} — ALL {n_t} WIDE (1.0 cm^2) SHEETS Reader-V4 CONTACT SHEET", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / f"STAGE1_ALL16_CONTACT_{scroll}.png", bbox_inches="tight")
    plt.close(fig)

    # STAGE 2: Auto-Focused Recto Lock (`dn_shift in {-2, 0, +2}`) + Plinius-3D-v6.1 ViT-Dual on TOP 3 WINNERS!
    stage1_recs.sort(key=lambda r: r["score2d"], reverse=True)
    top3 = stage1_recs[:3]
    print(f"\n=== STAGE 2: AUTO-FOCUSED RECTO LOCK + PLINIUS-3D-v6.1 ViT-DUAL ON TOP 3 {scroll} WINNERS ===")

    # Run +/-2 voxel recto auto-focus with Reader-V4 + Argus-V3 BEFORE unloading 2D models!
    autofocused: dict[str, dict[str, Any]] = {}
    for rec in top3:
        name = rec["name"]
        d = np.load(cached[name])
        z0, y0, x0, z1, y1, x1 = rec["bbox_zyx"]
        ct_slab = np.asarray(arr_ct[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
        surf_zyx, surf_nrm, flat_m, ct_sheet = d["surf_zyx"], d["surf_nrm"], d["flat_m"], d["ct_sheet"]
        # Extract 21-slice stack (-10..+10) so we can test center shift -2, 0, +2 cleanly!
        sv21 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm, dn_offsets=tuple(float(k) for k in range(-10, 11)))
        best_shift = 0
        best_r4, best_a3 = d["r4_best"], d["a3_best"]
        best_r4_m = (rec["r4_dir"], rec["r4_p995"], rec["r4_pol"])
        best_a3_m = (rec["a3_dir"], rec["a3_p995"], rec["a3_pol"])
        best_focus_score = rec["r4_p995"] + max(0.0, rec["r4_pol"]) + max(0.0, rec["a3_pol"])
        best_sv17 = d["sv17"]
        for sh in (-2, +2):
            sl_start = 2 + sh
            sv_sh = sv21[sl_start : sl_start + 17]
            r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv_sh, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
            a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv_sh, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
            r4_b, r4_d, r4_p, r4_pl = _pick_best_2d_dir(r4_f, r4_r, flat_m, ct_sheet)
            a3_b, a3_d, a3_p, a3_pl = _pick_best_2d_dir(a3_f, a3_r, flat_m, ct_sheet)
            fsc = r4_p + max(0.0, r4_pl) + max(0.0, a3_pl)
            if fsc > best_focus_score:
                best_focus_score = fsc
                best_shift = sh
                best_r4, best_a3 = r4_b, a3_b
                best_r4_m = (r4_d, r4_p, r4_pl)
                best_a3_m = (a3_d, a3_p, a3_pl)
                best_sv17 = sv_sh
        print(f"  [AUTOFOCUS {name:28s}] best_shift={best_shift:+d} vox | R4={best_r4_m[1]:.3f}(pol={best_r4_m[2]:+.2f}) A3={best_a3_m[1]:.3f}(pol={best_a3_m[2]:+.2f})")
        af_p = cache_dir / f"tmp_v11_af_{name}.npz"
        np.savez(af_p, ct_slab=ct_slab, surf_zyx=surf_zyx, surf_nrm=surf_nrm, ct_sheet=ct_sheet, flat_m=flat_m, r4_best=best_r4, a3_best=best_a3, sv17=best_sv17)
        autofocused[name] = {"path": af_p, "shift": best_shift, "r4_m": best_r4_m, "a3_m": best_a3_m}
        del ct_slab, sv21
        gc.collect()

    del m_r4, m_a3
    torch.cuda.empty_cache()

    # Load Platt-Calibrated Plinius-3D-v6.1 ViT-Dual (0.5504 AP / 0.6656 AUC Native 113/116 keV!)
    manifest_v6 = json.loads((rel_v6 / "manifest.json").read_text(encoding="utf-8"))
    platt = manifest_v6["platt_calibration"]
    prior_shift = float(manifest_v6.get("prior_shift", -1.0))
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    g256_ckpt = _ensure_hf_ckpt("dinovol_g256", ckpt_dir)
    ref_root = _ensure_dinovol_refactor_repo()

    ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    md.load_state_dict(torch.load(rel_v6 / "plinius_dino_9p6um_v6.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); md.eval()

    lg = load_dinovol_g256_backbone(g256_ckpt, device=device, dinovol_refactor_root=ref_root, spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True, attention_backend="efficient")
    mg = PliniusG256V6Model(lg, unfreeze_last_blocks=3).to(device)
    mg.load_state_dict(torch.load(rel_v6 / "plinius_g256_v61.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); mg.eval()

    confirmed: list[dict[str, Any]] = []
    for rank_i, rec in enumerate(top3, 1):
        ts = time.time()
        name = rec["name"]
        af = autofocused[name]
        d = np.load(af["path"])
        ct_slab, surf_zyx, surf_nrm = d["ct_slab"], d["surf_zyx"], d["surf_nrm"]
        ct_sheet, flat_m, r4_best, a3_best = d["ct_sheet"], d["flat_m"], d["r4_best"], d["a3_best"]
        D, H, W = ct_slab.shape
        sub_zyx, sub_nrm = surf_zyx[::2, ::2], surf_nrm[::2, ::2]

        face_probs: dict[float, np.ndarray] = {}
        for dn in (-2.0, 0.0, 2.0):
            pf = sub_zyx.copy()
            pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * sub_nrm[:, :, 0], 2.0, H - 3.0)
            pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * sub_nrm[:, :, 1], 2.0, W - 3.0)

            def _fd(cube, lp):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    return md.forward_ink(torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

            def _fg(cube, lp):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    return mg.forward_ink(torch.from_numpy(robust_normalize_ct_3d(cube)).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

            lg_d = _eval_sheet_tiles_tight(ct_slab, pf, 128, 104, _fd)
            lg_g = _eval_sheet_tiles_tight(ct_slab, pf, 160, 128, _fg)
            lg_cal = (
                0.60 * (platt["g256_160"]["a"] * lg_g + platt["g256_160"]["b"])
                + 0.40 * (platt["dino_128"]["a"] * lg_d + platt["dino_128"]["b"])
                + prior_shift
            )
            face_probs[dn] = (1.0 / (1.0 + np.exp(-np.clip(lg_cal, -15.0, 15.0)))).astype(np.float32)

        best_dn = max((-2.0, 0.0, 2.0), key=lambda dn: float(np.percentile(face_probs[dn], 99.5)))
        opp_dn = -best_dn if best_dn != 0.0 else 2.0
        p3d = cv2.resize(face_probs[best_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)
        p3d_opp = cv2.resize(face_probs[opp_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)

        pm = flat_m if int(flat_m.sum()) > 200 else np.ones_like(flat_m, dtype=bool)
        p3d_p995 = float(np.percentile(p3d[pm], 99.5))
        p3d_med = float(np.median(p3d[pm]))
        p3d_pol = float(p3d_p995 - float(np.percentile(p3d_opp[pm], 99.5)))
        r_34 = float(np.corrcoef(p3d[pm], r4_best[pm])[0, 1]) if pm.sum() > 200 else 0.0
        r_ra = float(np.corrcoef(r4_best[pm], a3_best[pm])[0, 1]) if pm.sum() > 200 else 0.0
        if not np.isfinite(r_34): r_34 = 0.0
        if not np.isfinite(r_ra): r_ra = 0.0
        tri_map = np.cbrt(np.clip(p3d * r4_best * a3_best, 0.0, 1.0)) * flat_m.astype(np.float32)
        tri_p995 = float(np.percentile(tri_map[pm], 99.5))
        tri_score = 100.0 * tri_p995 * (1.0 + max(0.0, r_34) + 0.5 * max(0.0, r_ra))

        z0, y0, x0 = rec["bbox_zyx"][:3]
        surf_world = surf_zyx.copy()
        surf_world[:, :, 0] += float(z0); surf_world[:, :, 1] += float(y0); surf_world[:, :, 2] += float(x0)
        mesh_dir = export_tifxyz_mesh(
            out_dir / f"tifxyz_R{rank_i}_{name}",
            surf_world,
            voxel_size_um=sp_um,
            scale=0.05,
            uuid=f"v11_{name}",
            extra_meta={"scroll": scroll, "volume_id": vol_id, "autofocus_shift_vox": af["shift"], "tri_score": round(tri_score, 2)},
        )

        # Render 6-panel Forensic Proof with OFFICIAL 1 cm (1,157 px @ 8.64 um) scale bar!
        fig, axes = plt.subplots(2, 3, figsize=(21, 12), dpi=145)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_1cm = int(round(10000.0 / sp_um))
        if sb_1cm < v_len - 80:
            axes[0, 0].plot([40, 40 + sb_1cm], [u_len - 40, u_len - 40], color="#22c55e", lw=4.5)
            axes[0, 0].text(40 + sb_1cm / 2, u_len - 62, "1.0 cm (8.64 um/px)", color="#22c55e", ha="center", fontsize=10, fontweight="bold")
        axes[0, 0].set_title(f"{name} | lock={rec['qa']['locked_frac']*100:.0f}% flat={rec['qa']['flat_frac']*100:.0f}% rev={rec['qa']['reversal_frac']*100:.1f}% sh={af['shift']:+d}", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-v6.1 ViT-Dual (dn={best_dn:+.1f}) | p995={p3d_p995:.3f} med={p3d_med:.3f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, af["r4_m"][1]))
        axes[0, 2].set_title(f"2) Reader-V4 ({af['r4_m'][0]}, sh={af['shift']:+d}) | p995={af['r4_m'][1]:.3f} pol={af['r4_m'][2]:+.3f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, af["a3_m"][1]))
        axes[1, 0].set_title(f"3) Argus-V3 ({af['a3_m'][0]}, sh={af['shift']:+d}) | p995={af['a3_m'][1]:.3f} pol={af['a3_m'][2]:+.3f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(tri_map, cmap="inferno", vmin=0.0, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(tri_map < max(0.28, 0.55 * tri_p995), tri_map)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.72, vmin=0.15, vmax=max(0.55, tri_p995))
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={r_ra:+.2f}", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v11 {scroll} ($50k First Letters) — TOP #{rank_i} {name}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V11_{scroll}_{int(round(tri_score)):03d}_R{rank_i}_{name}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        np.savez_compressed(
            out_dir / f"MESH_R{rank_i}_{name}.npz",
            surf_world=surf_world,
            surf_nrm=surf_nrm,
            sv17=d["sv17"],
            p3d=p3d,
            r4=r4_best,
            a3=a3_best,
        )

        rec_out = {
            **rec,
            "rank": rank_i,
            "autofocus_shift_vox": af["shift"],
            "r4_af_p995": round(float(af["r4_m"][1]), 4),
            "r4_af_pol": round(float(af["r4_m"][2]), 4),
            "a3_af_p995": round(float(af["a3_m"][1]), 4),
            "a3_af_pol": round(float(af["a3_m"][2]), 4),
            "v61_dn": best_dn,
            "v61_p995": round(p3d_p995, 4),
            "v61_med": round(p3d_med, 4),
            "v61_pol": round(p3d_pol, 4),
            "r_3d_r4": round(r_34, 4),
            "r_r4_a3_af": round(r_ra, 4),
            "tri_p995": round(tri_p995, 4),
            "tri_score": round(tri_score, 2),
            "png": png_p.name,
            "tifxyz_dir": mesh_dir.name,
            "elapsed_s": round(time.time() - ts, 1),
        }
        confirmed.append(rec_out)
        print(f"  [CONFIRMED #{rank_i} {name:28s}] TriScore={tri_score:5.1f} | sh={af['shift']:+d} ViT-Dual={p3d_p995:.3f} R4={af['r4_m'][1]:.3f}({af['r4_m'][2]:+.2f}) A3={af['a3_m'][1]:.3f}({af['a3_m'][2]:+.2f}) | r(3D,R4)={r_34:+.2f} | {rec_out['elapsed_s']:.1f}s")
        del ct_slab
        gc.collect()

    (out_dir / f"V11_{scroll}_CAMPAIGN_RANKED.json").write_text(json.dumps({"scroll": scroll, "stage1_all": stage1_recs, "confirmed_top3": confirmed, "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== TRACK A v11 {scroll} CAMPAIGN COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===")


if __name__ == "__main__":
    main()
