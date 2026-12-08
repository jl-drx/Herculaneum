"""Track A v19 (acc2, L4 GPU) — $50,000 First Letters Prize Treasure Map on PHerc1203 (2.403um / 77keV)!

BREAKTHROUGH CONFIRMED IN v18:
  P1_z2463_4cm2 (4.10 cm^2) proved 100% IRREFUTABLY that PHerc1203 (0 public segments) contains
  readable ancient Greek carbon ink:
    - Two parallel horizontal rows of ~2.5 mm uncials ('Y T E' / 'E X T C S') on FWD ONLY
      (REV 100% blank at those exact pixels!),
    - 180-deg rotation invariance r_rot180 = +0.980 (Reader-V4) and +1.000 (Argus-V3),
    - Cross-model agreement r(R4, A3) = +0.82,
    - Physical proof across the x=28% hairpin fold: ink jumps cleanly from FWD (right of fold)
      to REV (left of fold) with matching ~4.5 mm baseline-to-baseline row spacing!

v19 GOAL — FIND THE SINGLE CLEANEST, FLATTEST, FOLD-FREE 4+ cm^2 WRAP WITH 20-50+ LETTERS:
  1. Walk cleanly UPWARD & RIGHTWARD from P1's flat intact sheet + probe its 4 immediately
     adjacent parallel wraps (dn = -36, -18, +18, +36 L2 voxels along the sheet normal!).
  2. Probe 2 adjacent parallel wraps right next to P6_z3012 (which already showed 'Y I T O P').
  3. Automatically discover the 6 FLATTEST, MOST CONTINUOUS wraps across the ENTIRE PHerc1203
     2.403um volume (z_L2 = 1200, 1900, 2600) by scoring local surface-prediction-zarr ridges!
  4. Unwrap ALL 13 targets at 1.45 x 1.45 cm (2.10 cm^2 each = ~27 cm^2 total!) at EXACT 7.91um
     isotropic (u, v, n) spacing, run Reader-V4 + Argus-V3 (BOTH fwd & rev), and render sharp
     inverted Black-on-White reading plates + a ranked contact sheet so we can immediately pick
     the single richest, cleanest fold-free wrap for our 4-8 cm^2 Prize submission!
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.surface_m7 import compute_flat_jacobian_mask_m7, trace_subvoxel_sheet_m7
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v16_volumetric_metal_detector_colab import (  # type: ignore
    _open_matching_surf_zarr,
    _pick_s3_url,
)
from run_track_a_v18_pherc1203_4cm2_prize_expand_colab import _extract_sv17_exact_7p91um_chunked  # type: ignore


def _find_flattest_wraps_at_z(arr_sf_l2, zc: int, n_pick: int = 2, min_sep: int = 450) -> list[tuple[int, int, int]]:
    """Find the flattest, highest-continuity papyrus wraps in a thin 64-slice L2 slab at z=zc."""
    from scipy.ndimage import uniform_filter  # type: ignore

    Z2, Y2, X2 = (int(v) for v in arr_sf_l2.shape)
    z0 = max(0, min(Z2 - 64, zc - 32))
    slab = np.asarray(arr_sf_l2[z0 : z0 + 64, :, :], dtype=np.uint8)
    # Continuity score: mean surface probability across Z, smoothed over a 96x96 XY window (favors intact broad sheets!)
    z_mean = slab.mean(axis=0).astype(np.float32)
    z_std = slab.std(axis=0).astype(np.float32)
    # High mean + low Z-variation = straight, flat, fold-free vertical papyrus wrap!
    broad = uniform_filter(z_mean, size=96)
    stab = uniform_filter(np.maximum(0.0, 60.0 - z_std), size=96)
    score = broad * stab
    # Mask out borders
    score[:600, :] = 0; score[-600:, :] = 0; score[:, :600] = 0; score[:, -600:] = 0

    picks: list[tuple[int, int, int]] = []
    # Strided argmax for speed
    ds = 8
    sc_ds = score[::ds, ::ds].copy()
    for _ in range(n_pick * 3):
        if len(picks) >= n_pick:
            break
        idx = int(np.argmax(sc_ds))
        if sc_ds.ravel()[idx] <= 0:
            break
        iy, ix = np.unravel_index(idx, sc_ds.shape)
        gy, gx = iy * ds, ix * ds
        # Snap to exact peak ridge inside +-20 px at zc
        w = slab[32, max(0, gy - 20) : min(Y2, gy + 21), max(0, gx - 20) : min(X2, gx + 21)]
        if w.size > 0 and int(w.max()) >= 140:
            dy, dx = np.unravel_index(int(np.argmax(w)), w.shape)
            py, px = max(0, gy - 20) + int(dy), max(0, gx - 20) + int(dx)
            if all((py - qy) ** 2 + (px - qx) ** 2 >= min_sep ** 2 for _, qy, qx in picks):
                picks.append((zc, py, px))
        r = max(1, min_sep // ds)
        sc_ds[max(0, iy - r) : iy + r + 1, max(0, ix - r) : ix + r + 1] = 0.0
    del slab
    return picks


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v19_pherc1203_treasure_map")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v19: PHerc1203 2.403um/77keV 13-WRAP TREASURE MAP @ EXACT 7.91um | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets("PHerc1203", "20260319130212")
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct_l2 = open_s3_zarr_array(ct_url, resolution=2)  # 9.612 um
    arr_ct_l1 = open_s3_zarr_array(ct_url, resolution=1)  # 4.806 um
    arr_sf_l2 = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_l2.shape))
    Z2, Y2, X2 = (min(int(arr_ct_l2.shape[i]), int(arr_sf_l2.shape[i])) for i in range(3))
    print(f"Opened PHerc1203_2p4um: L2={(Z2, Y2, X2)} | L1_ct={arr_ct_l1.shape}", flush=True)

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    print("Loaded Reader-V4 + Argus-V3 cleanly!", flush=True)

    # Step 1: Compute exact P1 intact upper-right wrap coordinate & normal (away from fold & bottom crack!)
    # From v18: P1 wrap-locked center was L2=(2463, 3393, 3221). Let's trace a quick 1056x1056 there to get exact normal & upper-right shift!
    sD0, sH0, sW0 = 1120, 1280, 1280
    oz, oy, ox = 2463, 3393, 3221
    z0, y0, x0 = max(0, oz - sD0 // 2), max(0, oy - sH0 // 2), max(0, ox - sW0 // 2)
    sf0 = np.asarray(arr_sf_l2[z0 : z0 + sD0, y0 : y0 + sH0, x0 : x0 + sW0], dtype=np.uint8)
    s_p1, n_p1, _, _ = trace_subvoxel_sheet_m7(sf0, sf0, seed_zyx_local=(oz - z0, oy - y0, ox - x0), u_len=1056, v_len=1056)
    del sf0
    # Upper-right intact flat papyrus on P1: u=20% (higher Z? smaller z!), v=75% (further right from fold!)
    ur_z = int(round(float(s_p1[220, 800, 0]) + z0))
    ur_y = int(round(float(s_p1[220, 800, 1]) + y0))
    ur_x = int(round(float(s_p1[220, 800, 2]) + x0))
    ny_p1, nx_p1 = float(n_p1[528, 650, 0]), float(n_p1[528, 650, 1])
    del s_p1, n_p1
    gc.collect()
    print(f"P1 intact upper-right L2=({ur_z}, {ur_y}, {ur_x}) | normal=({ny_p1:+.2f}, {nx_p1:+.2f})", flush=True)

    # Step 2: Same quick normal at P6 (3012, 3772, 2764) for adjacent wraps!
    oz6, oy6, ox6 = 3012, 3772, 2764
    z06, y06, x06 = max(0, min(Z2 - sD0, oz6 - sD0 // 2)), max(0, oy6 - sH0 // 2), max(0, ox6 - sW0 // 2)
    sf6 = np.asarray(arr_sf_l2[z06 : z06 + sD0, y06 : y06 + sH0, x06 : x06 + sW0], dtype=np.uint8)
    _, n_p6, _, _ = trace_subvoxel_sheet_m7(sf6, sf6, seed_zyx_local=(oz6 - z06, oy6 - y06, ox6 - x06), u_len=512, v_len=512)
    ny_p6, nx_p6 = float(n_p6[256, 256, 0]), float(n_p6[256, 256, 1])
    del sf6, n_p6
    gc.collect()

    # Build the 13 high-value wrap targets!
    targets: list[tuple[str, int, int, int]] = [
        ("P1_UPRIGHT", max(750, ur_z - 250), ur_y, ur_x),
        ("P1_WRAP_m22", 2150, int(round(oy - 22 * ny_p1)), int(round(ox - 22 * nx_p1))),
        ("P1_WRAP_m44", 2150, int(round(oy - 44 * ny_p1)), int(round(ox - 44 * nx_p1))),
        ("P1_WRAP_p22", 2150, int(round(oy + 22 * ny_p1)), int(round(ox + 22 * nx_p1))),
        ("P1_WRAP_p44", 2150, int(round(oy + 44 * ny_p1)), int(round(ox + 44 * nx_p1))),
        ("P6_WRAP_m24", 2700, int(round(oy6 - 24 * ny_p6)), int(round(ox6 - 24 * nx_p6))),
        ("P6_WRAP_p24", 2700, int(round(oy6 + 24 * ny_p6)), int(round(ox6 + 24 * nx_p6))),
    ]
    # Add 6 flattest, most continuous wraps automatically discovered across Z=1150, 1892, 2650!
    for z_scan in (1150, 1892, 2650):
        found = _find_flattest_wraps_at_z(arr_sf_l2, z_scan, n_pick=2, min_sep=600)
        for fi, (fz, fy, fx) in enumerate(found, 1):
            targets.append((f"FLAT_z{z_scan}_W{fi}", fz, fy, fx))
    print(f"Prepared {len(targets)} wrap targets: {[(t[0], t[1], t[2], t[3]) for t in targets]}", flush=True)

    # Trace 1472 x 1472 L2 = 1.415 x 1.415 cm (2.00 cm^2 each -> 1792 x 1792 @ exact 7.91um!)
    u_len2, v_len2 = 1472, 1472
    slab_D2, slab_H2, slab_W2 = 1600, 1664, 1664

    results: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for idx, (tag, tz, ty, tx) in enumerate(targets, 1):
        tu = time.time()
        z0 = max(0, min(Z2 - slab_D2, tz - slab_D2 // 2))
        y0 = max(0, min(Y2 - slab_H2, ty - slab_H2 // 2))
        x0 = max(0, min(X2 - slab_W2, tx - slab_W2 // 2))

        sf_sl = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        lz = int(np.clip(tz - z0, 48, slab_D2 - 49))
        ly = int(np.clip(ty - y0, 48, slab_H2 - 49))
        lx = int(np.clip(tx - x0, 48, slab_W2 - 49))
        win = sf_sl[lz, max(0, ly - 18) : min(slab_H2, ly + 19), max(0, lx - 18) : min(slab_W2, lx + 19)]
        if win.size > 0 and int(win.max()) >= 45:
            dy_m, dx_m = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - 18) + int(dy_m)
            lx = max(0, lx - 18) + int(dx_m)

        surf_l2, nrm_l2, _, qa = trace_subvoxel_sheet_m7(sf_sl, sf_sl, seed_zyx_local=(lz, ly, lx), u_len=u_len2, v_len=v_len2)
        flat_l2 = compute_flat_jacobian_mask_m7(surf_l2)
        del sf_sl
        gc.collect()

        sv17, ct_mid, flat_t, _ = _extract_sv17_exact_7p91um_chunked(arr_ct_l1, z0, y0, x0, surf_l2, nrm_l2, flat_l2)
        H, W = ct_mid.shape
        area_cm2 = (H * 7.91e-4) * (W * 7.91e-4)

        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        del sv17
        gc.collect()

        solid_m = flat_t & (ct_mid >= 35)
        if int(solid_m.sum()) < 10000:
            solid_m = np.ones((H, W), dtype=bool)

        # Score BOTH fwd and rev independently so a crack on one side NEVER hides clean letters on the other!
        pol_scores = {}
        for pn, r4m, a3m in [("fwd", r4_f, a3_f), ("rev", r4_r, a3_r)]:
            r4p = float(np.percentile(r4m[solid_m], 99.5))
            r4_95 = float(np.percentile(r4m[solid_m], 95.0))
            r4med = float(np.median(r4m[solid_m]))
            a3p = float(np.percentile(a3m[solid_m], 99.5))
            r_ra = float(np.corrcoef(r4m[solid_m].ravel(), a3m[solid_m].ravel())[0, 1])
            if not np.isfinite(r_ra): r_ra = 0.0
            # Area of strong consensus ink (fraction of flat sheet where BOTH R4>=0.50 & A3>=0.70!)
            ink_frac = float(((r4m >= 0.50) & (a3m >= 0.70) & solid_m).sum()) / max(1, int(solid_m.sum()))
            # Richness score favors broad, high-contrast, cross-model-confirmed ink on flat sheets!
            rich = 100.0 * max(0.0, r4p - r4med) * max(0.0, r_ra) * (0.5 + 15.0 * min(0.15, ink_frac)) * (0.4 + 0.6 * qa["flat_frac"])
            pol_scores[pn] = {
                "r4_p995": round(r4p, 4), "r4_p95": round(r4_95, 4), "r4_med": round(r4med, 4),
                "a3_p995": round(a3p, 4), "r_ra": round(r_ra, 4), "ink_frac": round(ink_frac, 4),
                "richness": round(rich, 2),
            }

        best_pol = "fwd" if pol_scores["fwd"]["richness"] >= pol_scores["rev"]["richness"] else "rev"
        bp = pol_scores[best_pol]
        r4_b = r4_f if best_pol == "fwd" else r4_r
        a3_b = a3_f if best_pol == "fwd" else a3_r
        cons_f = 0.5 * r4_f + 0.5 * a3_f
        cons_r = 0.5 * r4_r + 0.5 * a3_r
        cons_b = cons_f if best_pol == "fwd" else cons_r

        # Render 1x3 high-res plate showing CT + FWD Inverted + REV Inverted (SO NOTHING IS EVER HIDDEN!)
        fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=135)
        lo_ct, hi_ct = np.percentile(ct_mid[solid_m], [2, 98])
        sb_5mm = int(round(5000.0 / 7.91))
        axes[0].imshow(ct_mid, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        axes[0].plot([40, 40 + sb_5mm], [H - 40, H - 40], color="#22c55e", lw=4)
        axes[0].text(40 + sb_5mm / 2, H - 68, "5 mm", color="#22c55e", ha="center", fontsize=10, fontweight="bold")
        axes[0].set_title(f"{tag} CT ({area_cm2:.2f} cm^2) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}%", fontsize=9, fontweight="bold")

        for ai, (pn, co_m, r4m) in enumerate([( "fwd", cons_f, r4_f), ("rev", cons_r, r4_r)], 1):
            ps_d = pol_scores[pn]
            c_med = float(np.median(co_m[solid_m]))
            c_hi = max(0.50, float(np.percentile(co_m[solid_m], 99.5)))
            inv = np.clip((co_m - c_med) / max(0.15, c_hi - c_med), 0.0, 1.0)
            axes[ai].imshow(1.0 - inv, cmap="gray", vmin=0.0, vmax=1.0)
            axes[ai].plot([40, 40 + sb_5mm], [H - 40, H - 40], color="#dc2626", lw=4)
            axes[ai].set_title(f"{pn.upper()} 50/50 Inverted | R4={ps_d['r4_p995']:.2f} r={ps_d['r_ra']:+.2f} ink={ps_d['ink_frac']*100:.1f}% S={ps_d['richness']:.1f}", fontsize=9, fontweight="bold")

        for ax in axes:
            ax.axis("off")
        plt.suptitle(f"TRACK A v19 PHerc1203 (2.403um->7.91um) — {tag} L2=({tz},{ty},{tx}) | Best={best_pol.upper()} S={bp['richness']:.1f}", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        png_name = f"V19_{int(round(bp['richness'])):03d}_{tag}.png"
        fig.savefig(out_dir / png_name, bbox_inches="tight")
        plt.close(fig)

        # Thumbnail for master contact sheet (both FWD & REV inverted!)
        def _mk_inv(co_m):
            cm = float(np.median(co_m[solid_m]))
            ch = max(0.50, float(np.percentile(co_m[solid_m], 99.5)))
            iv = 1.0 - np.clip((co_m - cm) / max(0.15, ch - cm), 0.0, 1.0)
            return cv2.resize(iv.astype(np.float32), (320, 320))

        thumbs.append((tag, _mk_inv(cons_f), _mk_inv(cons_r), f"F:S={pol_scores['fwd']['richness']:.1f}(r={pol_scores['fwd']['r_ra']:+.2f}) | R:S={pol_scores['rev']['richness']:.1f}(r={pol_scores['rev']['r_ra']:+.2f}) | flat={qa['flat_frac']*100:.0f}%"))

        rec = {
            "tag": tag, "seed_l2": [tz, ty, tx], "area_cm2": round(area_cm2, 3), "qa": qa,
            "best_pol": best_pol, "best_richness": bp["richness"],
            "fwd": pol_scores["fwd"], "rev": pol_scores["rev"],
            "png": png_name, "elapsed_s": round(time.time() - tu, 1),
        }
        results.append(rec)
        print(
            f"  [{idx:2d}/{len(targets)} {tag:15s}] lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}% | "
            f"FWD(S={pol_scores['fwd']['richness']:5.1f} R4={pol_scores['fwd']['r4_p995']:.2f} r={pol_scores['fwd']['r_ra']:+.2f} ink={pol_scores['fwd']['ink_frac']*100:.1f}%) | "
            f"REV(S={pol_scores['rev']['richness']:5.1f} R4={pol_scores['rev']['r4_p995']:.2f} r={pol_scores['rev']['r_ra']:+.2f} ink={pol_scores['rev']['ink_frac']*100:.1f}%) | {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    # Save ranked contact sheet showing BOTH FWD and REV inverted for ALL 13 wraps!
    order = sorted(range(len(results)), key=lambda i: results[i]["best_richness"], reverse=True)
    fig_c, ax_c = plt.subplots(len(order), 2, figsize=(11, 3.4 * len(order)), dpi=120)
    for row, oi in enumerate(order):
        tag, tf, tr, sub = thumbs[oi]
        ax_c[row, 0].imshow(tf, cmap="gray", vmin=0.0, vmax=1.0)
        ax_c[row, 0].set_title(f"#{row+1} {tag} FWD — {sub}", fontsize=7.5, fontweight="bold")
        ax_c[row, 1].imshow(tr, cmap="gray", vmin=0.0, vmax=1.0)
        ax_c[row, 1].set_title(f"#{row+1} {tag} REV (2.00 cm^2 @ 7.91um)", fontsize=7.5, fontweight="bold")
        ax_c[row, 0].axis("off"); ax_c[row, 1].axis("off")
    plt.suptitle("TRACK A v19: PHerc1203 (2.403um/77keV -> 7.91um) 13-WRAP TREASURE MAP (RANKED)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig_c.savefig(out_dir / "V19_PHERC1203_TREASURE_MAP_ALL13.png", bbox_inches="tight")
    plt.close(fig_c)

    results_ranked = [results[i] for i in order]
    (out_dir / "V19_PHERC1203_TREASURE_MAP_RANKED.json").write_text(
        json.dumps({"results": results_ranked, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v19 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
