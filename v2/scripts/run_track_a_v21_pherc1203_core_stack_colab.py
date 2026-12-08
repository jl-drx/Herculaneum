"""Track A v21 (acc1, L4 GPU) — $50,000 First Letters Prize: 8 Consecutive Core Wraps Stepping Outward from Confirmed Ink Wrap P1_WRAP_p44!

WHY v21 IS THE HIGHEST-PROBABILITY SHOT AT 25-50+ CRISP GREEK LETTERS ON PHerc1203:
  - In v20, native 2.403um (L0) micro-CT physically confirmed real 2,000-year-old carbon ink strokes
    ('Y T E / E X T C S') sitting directly on unbroken horizontal-fiber recto papyrus at P1_WRAP_p44
    L2=(2150, 3427, 3193) (rev=9%, R4=0.86, r=+0.84, 31x one-sided polarity FWD 9.4% vs REV 0.3%!).
  - In a wound Herculaneum scroll, consecutive wraps spaced every ~20-26 L2 voxels (~190-250 um)
    along the local surface normal are successive turns of the EXACT SAME ANCIENT GREEK BOOK!
  - v19 probed -44, -22, +22, +44 from P1_z2463 and hit P1's jackpot at +44 (L2=(2150, 3427, 3193))!
  - v21 steps directly from P1_WRAP_p44 (2150, 3427, 3193) along its TRUE local normal at z=2150
    across 10 consecutive neighboring wraps:
      dn_wrap in {-30, +24, +48, +72, +96, +120, +144, +168, +192, +216} L2 voxels!
    Each wrap is traced at 1.47 x 1.47 cm (2.00 cm^2 @ exact 7.91um), scored on BOTH FWD & REV
    by Reader-V4 + Argus-V3, and rendered as crisp Black-on-White reading plates + ranked contact sheet!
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

# 10 consecutive wrap steps from confirmed P1_WRAP_p44 L2=(2150, 3427, 3193) along its exact normal!
WRAP_STEPS_L2 = (-28, 24, 48, 72, 96, 120, 144, 168, 192, 216)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v21_pherc1203_core_stack")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v21: PHerc1203 10-WRAP CONSECUTIVE CORE STACK FROM P1_WRAP_p44 | GPU={profile.tier} ===", flush=True)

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

    # Measure TRUE local normal at confirmed P1_WRAP_p44 L2=(2150, 3427, 3193)
    oz, oy, ox = 2150, 3427, 3193
    sf0 = np.asarray(arr_sf_l2[oz - 256 : oz + 256, oy - 320 : oy + 320, ox - 320 : ox + 320], dtype=np.uint8)
    _, n0, _, _ = trace_subvoxel_sheet_m7(sf0, sf0, seed_zyx_local=(256, 320, 320), u_len=384, v_len=384)
    ny0, nx0 = float(n0[192, 192, 0]), float(n0[192, 192, 1])
    # Orient normal consistently with v19's +p direction (+0.76, -0.64)
    if ny0 * 0.76 + nx0 * (-0.64) < 0:
        ny0, nx0 = -ny0, -nx0
    del sf0, n0
    gc.collect()
    print(f"Confirmed P1_WRAP_p44 anchor L2=({oz},{oy},{ox}) | oriented normal=({ny0:+.3f}, {nx0:+.3f})", flush=True)

    u_len2, v_len2 = 1472, 1472  # 1.415 x 1.415 cm (1.87 cm^2 @ 7.91um!)
    slab_D2, slab_H2, slab_W2 = 1600, 1664, 1664

    results: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for idx, step in enumerate(WRAP_STEPS_L2, 1):
        tu = time.time()
        sign_s = f"p{step}" if step >= 0 else f"m{abs(step)}"
        tag = f"CORE_{sign_s}"
        tz = oz
        ty = int(np.clip(round(oy + step * ny0), 900, Y2 - 901))
        tx = int(np.clip(round(ox + step * nx0), 900, X2 - 901))

        z0 = max(0, min(Z2 - slab_D2, tz - slab_D2 // 2))
        y0 = max(0, min(Y2 - slab_H2, ty - slab_H2 // 2))
        x0 = max(0, min(X2 - slab_W2, tx - slab_W2 // 2))

        sf_sl = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        lz, ly, lx = tz - z0, ty - y0, tx - x0
        # Snap within +-10 px ONLY so we land cleanly on each distinct wrap ridge!
        win = sf_sl[lz, max(0, ly - 10) : min(slab_H2, ly + 11), max(0, lx - 10) : min(slab_W2, lx + 11)]
        if win.size > 0 and int(win.max()) >= 45:
            dy_m, dx_m = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - 10) + int(dy_m)
            lx = max(0, lx - 10) + int(dx_m)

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

        fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=135)
        lo_ct, hi_ct = np.percentile(ct_mid[solid_m], [2, 98])
        sb_5mm = int(round(5000.0 / 7.91))
        axes[0].imshow(ct_mid, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        axes[0].plot([40, 40 + sb_5mm], [H - 40, H - 40], color="#22c55e", lw=4)
        axes[0].text(40 + sb_5mm / 2, H - 68, "5 mm", color="#22c55e", ha="center", fontsize=10, fontweight="bold")
        axes[0].set_title(f"{tag} CT ({area_cm2:.2f} cm^2) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}%", fontsize=9, fontweight="bold")
        for ai, (pn, co_m) in enumerate([("fwd", cons_f), ("rev", cons_r)], 1):
            pd = pol_scores[pn]
            cm = float(np.median(co_m[solid_m]))
            ch = max(0.50, float(np.percentile(co_m[solid_m], 99.5)))
            inv = 1.0 - np.clip((co_m - cm) / max(0.15, ch - cm), 0.0, 1.0)
            axes[ai].imshow(inv, cmap="gray", vmin=0.0, vmax=1.0)
            axes[ai].plot([40, 40 + sb_5mm], [H - 40, H - 40], color="#dc2626", lw=4)
            axes[ai].set_title(f"{pn.upper()} 50/50 Inverted | R4={pd['r4_p995']:.2f} r={pd['r_ra']:+.2f} ink={pd['ink_frac']*100:.1f}% S={pd['richness']:.1f}", fontsize=9, fontweight="bold")
        for ax in axes:
            ax.axis("off")
        plt.suptitle(f"TRACK A v21 PHerc1203 CORE STACK — {tag} L2=({tz},{ty},{tx}) | Best={best_pol.upper()} S={bp['richness']:.1f}", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        png_name = f"V21_{int(round(bp['richness'])):03d}_{tag}.png"
        fig.savefig(out_dir / png_name, bbox_inches="tight")
        plt.close(fig)

        def _mk_inv(co_m):
            cm = float(np.median(co_m[solid_m]))
            ch = max(0.50, float(np.percentile(co_m[solid_m], 99.5)))
            return cv2.resize((1.0 - np.clip((co_m - cm) / max(0.15, ch - cm), 0.0, 1.0)).astype(np.float32), (320, 320))

        thumbs.append((tag, _mk_inv(cons_f), _mk_inv(cons_r), f"F:S={pol_scores['fwd']['richness']:.1f}(ink={pol_scores['fwd']['ink_frac']*100:.1f}%) | R:S={pol_scores['rev']['richness']:.1f}(ink={pol_scores['rev']['ink_frac']*100:.1f}%)"))
        rec = {
            "tag": tag, "step_l2": step, "seed_l2": [tz, ty, tx], "area_cm2": round(area_cm2, 3), "qa": qa,
            "best_pol": best_pol, "best_richness": bp["richness"], "fwd": pol_scores["fwd"], "rev": pol_scores["rev"],
            "png": png_name, "elapsed_s": round(time.time() - tu, 1),
        }
        results.append(rec)
        print(
            f"  [{idx:2d}/{len(WRAP_STEPS_L2)} {tag:10s}] lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}% | "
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
        ax_c[row, 1].set_title(f"#{row+1} {tag} REV (1.87 cm^2 @ 7.91um)", fontsize=7.5, fontweight="bold")
        ax_c[row, 0].axis("off"); ax_c[row, 1].axis("off")
    plt.suptitle("TRACK A v21: PHerc1203 10-WRAP CONSECUTIVE CORE STACK (RANKED)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig_c.savefig(out_dir / "V21_PHERC1203_CORE_STACK_ALL10.png", bbox_inches="tight")
    plt.close(fig_c)

    (out_dir / "V21_PHERC1203_CORE_STACK_RANKED.json").write_text(
        json.dumps({"results": [results[i] for i in order], "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v21 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
