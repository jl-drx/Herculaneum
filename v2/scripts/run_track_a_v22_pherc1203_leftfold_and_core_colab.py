"""Track A v22 (acc2, L4 GPU) — $50,000 First Letters Prize:
1. P1_LEFT_FOLD_4cm2 (4.10 cm^2 + tifxyz): Seed strictly on the LEFT half of P1_z2463's hairpin fold
   (u=32%, v=14%, where v18 REV ALREADY showed 3 parallel Greek letter lines 'P/M', 'C/E', 'G'!)
   and trace cleanly leftward into the column continuation!
2. P1_BELOW_CRACK_4cm2 (4.10 cm^2 + tifxyz): Seed cleanly below P1's horizontal crack (z=2950) on the
   same recto stack to check rows 3-7 below 'Y T E / E X T C S'.
3. 8 Systematic Inner-Core Wraps covering the ENTIRE intact inner core of PHerc1203_2p4um
   (y in [2200..4400], x in [2000..4800], z in {1600, 2300, 3000}) at exact 7.91um (1.87 cm^2 each)
   to map EVERY readable column across the entire 2.403um / 77keV scroll!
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
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    trace_subvoxel_sheet_m7,
)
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


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v22_pherc1203_leftfold_and_core")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v22: PHerc1203 P1_LEFT_FOLD + BELOW_CRACK + 8 INNER-CORE COLUMNS | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets("PHerc1203", "20260319130212")
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct_l2 = open_s3_zarr_array(ct_url, resolution=2)
    arr_ct_l1 = open_s3_zarr_array(ct_url, resolution=1)
    arr_sf_l2 = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_l2.shape))
    Z2, Y2, X2 = (min(int(arr_ct_l2.shape[i]), int(arr_sf_l2.shape[i])) for i in range(3))

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    print("Loaded Reader-V4 + Argus-V3 cleanly!", flush=True)

    # Step 1: Locate exact on-surface world coord of P1's LEFT-of-fold 3-line REV letters (u=30%, v=14%)!
    nz, ny_c, nx_c = 2463, 3393, 3221
    sD, sH, sW = 2240, 2368, 2368
    z0p = max(0, min(Z2 - sD, nz - sD // 2))
    y0p = max(0, min(Y2 - sH, ny_c - sH // 2))
    x0p = max(0, min(X2 - sW, nx_c - sW // 2))
    sf_p = np.asarray(arr_sf_l2[z0p : z0p + sD, y0p : y0p + sH, x0p : x0p + sW], dtype=np.uint8)
    surf_p1, _, _, _ = trace_subvoxel_sheet_m7(sf_p, sf_p, seed_zyx_local=(nz - z0p, ny_c - y0p, nx_c - x0p), u_len=2112, v_len=2112)
    del sf_p
    lu, lv = int(0.30 * 2111), int(0.14 * 2111)
    lf_z = int(round(float(surf_p1[lu, lv, 0]) + z0p))
    lf_y = int(round(float(surf_p1[lu, lv, 1]) + y0p))
    lf_x = int(round(float(surf_p1[lu, lv, 2]) + x0p))
    del surf_p1
    gc.collect()
    print(f"Located P1_LEFT_FOLD (3-line REV region) L2=({lf_z}, {lf_y}, {lf_x})!", flush=True)

    # Build 10 high-value targets: 2 big 4.10 cm^2 P1 continuations + 8 inner-core quadrants!
    # (tag, z, y, x, u_len2, v_len2, export_mesh)
    targets = [
        ("P1_LEFT_FOLD_4cm2", lf_z, lf_y, lf_x, 2112, 2112, True),
        ("P1_BELOW_CRACK", 2920, 3427, 3193, 1472, 1472, False),
        ("CORE_NW_z1800", 1800, 2700, 2500, 1472, 1472, False),
        ("CORE_NE_z1800", 1800, 2700, 3900, 1472, 1472, False),
        ("CORE_SW_z1800", 1800, 4000, 2500, 1472, 1472, False),
        ("CORE_SE_z1800", 1800, 4000, 3900, 1472, 1472, False),
        ("CORE_NW_z2600", 2600, 2700, 2600, 1472, 1472, False),
        ("CORE_NE_z2600", 2600, 2700, 4000, 1472, 1472, False),
        ("CORE_SW_z2600", 2600, 4000, 2600, 1472, 1472, False),
        ("CORE_SE_z2600", 2600, 4000, 4000, 1472, 1472, False),
    ]

    results: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for idx, (tag, tz, ty, tx, u2, v2, do_mesh) in enumerate(targets, 1):
        tu = time.time()
        slab_D2 = u2 + 128
        slab_H2 = v2 + 256
        slab_W2 = v2 + 256
        z0 = max(0, min(Z2 - slab_D2, tz - slab_D2 // 2))
        y0 = max(0, min(Y2 - slab_H2, ty - slab_H2 // 2))
        x0 = max(0, min(X2 - slab_W2, tx - slab_W2 // 2))

        sf_sl = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        lz = int(np.clip(tz - z0, 48, slab_D2 - 49))
        ly = int(np.clip(ty - y0, 48, slab_H2 - 49))
        lx = int(np.clip(tx - x0, 48, slab_W2 - 49))
        rad = 8 if "P1_" in tag else 32
        win = sf_sl[lz, max(0, ly - rad) : min(slab_H2, ly + rad + 1), max(0, lx - rad) : min(slab_W2, lx + rad + 1)]
        if win.size > 0 and int(win.max()) >= 45:
            dy_m, dx_m = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - rad) + int(dy_m)
            lx = max(0, lx - rad) + int(dx_m)

        surf_l2, nrm_l2, _, qa = trace_subvoxel_sheet_m7(sf_sl, sf_sl, seed_zyx_local=(lz, ly, lx), u_len=u2, v_len=v2)
        flat_l2 = compute_flat_jacobian_mask_m7(surf_l2)
        del sf_sl
        gc.collect()

        sv17, ct_mid, flat_t, surf_w_l1 = _extract_sv17_exact_7p91um_chunked(arr_ct_l1, z0, y0, x0, surf_l2, nrm_l2, flat_l2)
        H, W = ct_mid.shape
        area_cm2 = (H * 7.91e-4) * (W * 7.91e-4)
        if do_mesh:
            export_tifxyz_mesh(out_dir / f"{tag}_tifxyz", surf_w_l1 * 2.0, voxel_size_um=2.403, scale=0.05, uuid=tag)
        del surf_w_l1

        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        del sv17
        gc.collect()

        solid_m = flat_t & (ct_mid >= 35)
        if int(solid_m.sum()) < 10000:
            solid_m = np.ones((H, W), dtype=bool)

        pol_scores = {}
        for pn, r4m, a3m in [("fwd", r4_f, a3_f), ("rev", r4_r, a3_r)]:
            r4p = float(np.percentile(r4m[solid_m], 99.5))
            r4med = float(np.median(r4m[solid_m]))
            a3p = float(np.percentile(a3m[solid_m], 99.5))
            r_ra = float(np.corrcoef(r4m[solid_m].ravel(), a3m[solid_m].ravel())[0, 1])
            if not np.isfinite(r_ra): r_ra = 0.0
            ink_frac = float(((r4m >= 0.50) & (a3m >= 0.70) & solid_m).sum()) / max(1, int(solid_m.sum()))
            rich = 100.0 * max(0.0, r4p - r4med) * max(0.0, r_ra) * (0.5 + 15.0 * min(0.15, ink_frac)) * (0.4 + 0.6 * qa["flat_frac"])
            pol_scores[pn] = {
                "r4_p995": round(r4p, 4), "r4_med": round(r4med, 4), "a3_p995": round(a3p, 4),
                "r_ra": round(r_ra, 4), "ink_frac": round(ink_frac, 4), "richness": round(rich, 2),
            }

        best_pol = "fwd" if pol_scores["fwd"]["richness"] >= pol_scores["rev"]["richness"] else "rev"
        bp = pol_scores[best_pol]
        cons_f, cons_r = 0.5 * r4_f + 0.5 * a3_f, 0.5 * r4_r + 0.5 * a3_r

        fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_mid[solid_m], [2, 98])
        sb_px = int(round((10000.0 if area_cm2 > 3.0 else 5000.0) / 7.91))
        sb_lbl = "1.0 cm" if area_cm2 > 3.0 else "5 mm"
        axes[0].imshow(ct_mid, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        axes[0].plot([45, 45 + sb_px], [H - 45, H - 45], color="#22c55e", lw=4)
        axes[0].text(45 + sb_px / 2, H - 75, sb_lbl, color="#22c55e", ha="center", fontsize=10, fontweight="bold")
        axes[0].set_title(f"{tag} CT ({area_cm2:.2f} cm^2) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}%", fontsize=9, fontweight="bold")
        for ai, (pn, co_m) in enumerate([("fwd", cons_f), ("rev", cons_r)], 1):
            pd = pol_scores[pn]
            cm = float(np.median(co_m[solid_m]))
            ch = max(0.50, float(np.percentile(co_m[solid_m], 99.5)))
            inv = 1.0 - np.clip((co_m - cm) / max(0.15, ch - cm), 0.0, 1.0)
            axes[ai].imshow(inv, cmap="gray", vmin=0.0, vmax=1.0)
            axes[ai].plot([45, 45 + sb_px], [H - 45, H - 45], color="#dc2626", lw=4)
            axes[ai].set_title(f"{pn.upper()} 50/50 Inverted | R4={pd['r4_p995']:.2f} r={pd['r_ra']:+.2f} ink={pd['ink_frac']*100:.1f}% S={pd['richness']:.1f}", fontsize=9, fontweight="bold")
        for ax in axes:
            ax.axis("off")
        plt.suptitle(f"TRACK A v22 PHerc1203 — {tag} L2=({tz},{ty},{tx}) | Best={best_pol.upper()} S={bp['richness']:.1f}", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        png_name = f"V22_{int(round(bp['richness'])):03d}_{tag}.png"
        fig.savefig(out_dir / png_name, bbox_inches="tight")
        plt.close(fig)

        def _mk_inv(co_m):
            cm = float(np.median(co_m[solid_m]))
            ch = max(0.50, float(np.percentile(co_m[solid_m], 99.5)))
            return cv2.resize((1.0 - np.clip((co_m - cm) / max(0.15, ch - cm), 0.0, 1.0)).astype(np.float32), (320, 320))

        thumbs.append((tag, _mk_inv(cons_f), _mk_inv(cons_r), f"F:S={pol_scores['fwd']['richness']:.1f}(ink={pol_scores['fwd']['ink_frac']*100:.1f}%) | R:S={pol_scores['rev']['richness']:.1f}(ink={pol_scores['rev']['ink_frac']*100:.1f}%)"))
        rec = {
            "tag": tag, "seed_l2": [tz, ty, tx], "area_cm2": round(area_cm2, 3), "qa": qa,
            "best_pol": best_pol, "best_richness": bp["richness"], "fwd": pol_scores["fwd"], "rev": pol_scores["rev"],
            "png": png_name, "elapsed_s": round(time.time() - tu, 1),
        }
        results.append(rec)
        print(
            f"  [{idx:2d}/{len(targets)} {tag:17s}] {area_cm2:.2f}cm2 | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}% | "
            f"FWD(S={pol_scores['fwd']['richness']:5.1f} R4={pol_scores['fwd']['r4_p995']:.2f} r={pol_scores['fwd']['r_ra']:+.2f} ink={pol_scores['fwd']['ink_frac']*100:.1f}%) | "
            f"REV(S={pol_scores['rev']['richness']:5.1f} R4={pol_scores['rev']['r4_p995']:.2f} r={pol_scores['rev']['r_ra']:+.2f} ink={pol_scores['rev']['ink_frac']*100:.1f}%) | {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    order = sorted(range(len(results)), key=lambda i: results[i]["best_richness"], reverse=True)
    fig_c, ax_c = plt.subplots(len(order), 2, figsize=(11, 3.4 * len(order)), dpi=120)
    for row, oi in enumerate(order):
        tag, tf, tr, sub = thumbs[oi]
        ax_c[row, 0].imshow(tf, cmap="gray", vmin=0.0, vmax=1.0)
        ax_c[row, 0].set_title(f"#{row+1} {tag} FWD — {sub}", fontsize=7.5, fontweight="bold")
        ax_c[row, 1].imshow(tr, cmap="gray", vmin=0.0, vmax=1.0)
        ax_c[row, 1].set_title(f"#{row+1} {tag} REV ({results[oi]['area_cm2']:.2f} cm^2)", fontsize=7.5, fontweight="bold")
        ax_c[row, 0].axis("off"); ax_c[row, 1].axis("off")
    plt.suptitle("TRACK A v22: PHerc1203 P1_LEFT_FOLD + FULL INNER CORE (RANKED)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig_c.savefig(out_dir / "V22_PHERC1203_LEFTFOLD_CORE_ALL10.png", bbox_inches="tight")
    plt.close(fig_c)

    (out_dir / "V22_PHERC1203_LEFTFOLD_CORE_RANKED.json").write_text(
        json.dumps({"results": [results[i] for i in order], "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v22 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
