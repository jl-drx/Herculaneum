"""Track A v17D: PHerc1203 (2.403um / 77keV) Exact 7.91um Wide-Field (1.0 x 1.0 cm) Carbon+Ink Test.

Hypothesis test on PHerc1203_2p4um (the ONLY First Letters 2027 scroll scanned at 2.403um / 77keV):
- In v17A, feeding 4.806um (1.65x zoomed-in) SV17 into 7.91um-trained Reader-V4 + Argus-V3 produced
  strong one-sided polarity contrast (r4_pol = +0.27 to +0.28, r(R4, A3) = +0.81 to +0.89) on
  fold-free sheets (P2_z3030, P6_z3012, P1_z2463, P5_z2463), while 3D metal correlation was low
  (r = +0.09 to +0.17) and the 4.9 x 5.5 mm field of view was too small (~1.5 letters wide).
- v17D decisively tests whether this is REAL CARBON INK (blurred by 1.65x scale mismatch in v17A)
  or papyrus fiber noise by:
  1. Tracing WIDE 1.01 x 1.01 cm sheets on L2 (9.612um, 100% aligned with surface-prediction-zarr).
  2. Resampling the L1 (4.806um) CT volume directly at EXACT 7.91um isotropic spacing along
     (u, v, normal) so every pixel AND every SV17 slice step matches Reader-V4 & Argus-V3 1:1!
  3. Scoring BOTH fwd & rev polarities with Reader-V4 + Argus-V3 and rendering crisp 1.0 x 1.0 cm
     wide-field proofs (room for 3-4 rows x 5-6 Greek letters) with an exact 5 mm scale bar.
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
from scipy.ndimage import map_coordinates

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
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _pick_best_2d_dir  # type: ignore
from run_track_a_v16_volumetric_metal_detector_colab import (  # type: ignore
    _open_matching_surf_zarr,
    _pick_s3_url,
)

# Exact L2 (9.612 um) coordinates from v17A top polarity hits + 1 smooth mid-scroll reference
TARGETS_L2 = [
    ("P2_z3030_wide", 3030, 3585, 3823),   # v17A fold-free lock=91%, r4_pol=+0.28, r(R4,A3)=+0.81
    ("P6_z3012_wide", 3012, 3772, 2764),   # v17A fold-free lock=96%, r4_pol=+0.28, r(R4,A3)=+0.83
    ("P1_z2463_wide", 2463, 3587, 3485),   # v17A #1 score=103.3, r4_pol=+0.27, r(R4,A3)=+0.84
    ("P5_z2463_wide", 2463, 2938, 2262),   # v17A r(R4,A3)=+0.89
    ("P7_z3019_wide", 3019, 3238, 2545),   # v17A lock=92%, r4_pol=+0.25
    ("MID_z1892_wide", 1892, 3300, 3300),  # Mid-scroll smooth reference sheet
]


def _extract_sv17_exact_7p91um(
    arr_ct_l1,
    z0_l2: int,
    y0_l2: int,
    x0_l2: int,
    surf_l2: np.ndarray,
    nrm_l2: np.ndarray,
    flat_l2: np.ndarray,
    target_um: float = 7.91,
    l1_um: float = 4.806,
    l2_um: float = 9.612,
    n_slices: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample L2 traced sheet (9.612um) to EXACT 7.91um isotropic grid and extract SV17 from L1 (4.806um)!

    Every (u, v) pixel = 7.91 um, and every normal step dn = 7.91 um (1.64586 L1 voxels)!
    """
    import cv2  # type: ignore

    u2, v2, _ = surf_l2.shape
    scale_l2_to_7p91 = l2_um / target_um  # 9.612 / 7.91 = 1.21517
    u_t = max(256, (int(round(u2 * scale_l2_to_7p91)) // 64) * 64)
    v_t = max(256, (int(round(v2 * scale_l2_to_7p91)) // 64) * 64)

    # Global L1 coordinates of the traced sheet on exact 7.91um grid
    sz_l1 = cv2.resize((surf_l2[:, :, 0] + float(z0_l2)) * 2.0, (v_t, u_t), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sy_l1 = cv2.resize((surf_l2[:, :, 1] + float(y0_l2)) * 2.0, (v_t, u_t), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sx_l1 = cv2.resize((surf_l2[:, :, 2] + float(x0_l2)) * 2.0, (v_t, u_t), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ny = cv2.resize(nrm_l2[:, :, 0].astype(np.float32), (v_t, u_t), interpolation=cv2.INTER_LINEAR)
    nx = cv2.resize(nrm_l2[:, :, 1].astype(np.float32), (v_t, u_t), interpolation=cv2.INTER_LINEAR)
    nn = np.sqrt(ny * ny + nx * nx) + 1e-6
    ny /= nn
    nx /= nn
    flat_t = cv2.resize(flat_l2.astype(np.uint8), (v_t, u_t), interpolation=cv2.INTER_NEAREST) > 0

    step_l1 = target_um / l1_um  # 7.91 / 4.806 = 1.64586 L1 voxels per slice!
    half = n_slices // 2
    pad = int(np.ceil(half * step_l1)) + 4

    Z1, Y1, X1 = (int(v) for v in arr_ct_l1.shape)
    sv = np.zeros((n_slices, u_t, v_t), dtype=np.uint8)
    offsets = (np.arange(n_slices, dtype=np.float32) - half) * step_l1

    strip_u = 160
    for u0 in range(0, u_t, strip_u):
        u1 = min(u_t, u0 + strip_u)
        sz_s = sz_l1[u0:u1]
        sy_s = sy_l1[u0:u1]
        sx_s = sx_l1[u0:u1]
        ny_s = ny[u0:u1]
        nx_s = nx[u0:u1]

        cz0 = max(0, int(np.floor(sz_s.min())) - 2)
        cz1 = min(Z1, int(np.ceil(sz_s.max())) + 3)
        cy0 = max(0, int(np.floor(sy_s.min())) - pad)
        cy1 = min(Y1, int(np.ceil(sy_s.max())) + pad + 1)
        cx0 = max(0, int(np.floor(sx_s.min())) - pad)
        cx1 = min(X1, int(np.ceil(sx_s.max())) + pad + 1)

        ct_block = np.asarray(arr_ct_l1[cz0:cz1, cy0:cy1, cx0:cx1], dtype=np.float32)
        zz_g = sz_s - float(cz0)
        for si, off in enumerate(offsets):
            yy_g = (sy_s + off * ny_s) - float(cy0)
            xx_g = (sx_s + off * nx_s) - float(cx0)
            sampled = map_coordinates(ct_block, [zz_g, yy_g, xx_g], order=1, mode="nearest")
            sv[si, u0:u1, :] = np.clip(np.rint(sampled), 0, 255).astype(np.uint8)
        del ct_block

    ct_mid = sv[half].copy()
    return sv, ct_mid, flat_t


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v17d_pherc1203_7p9um")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v17D: PHerc1203 2.403um/77keV -> EXACT 7.91um WIDE-FIELD (1.0 x 1.0 cm) | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets("PHerc1203", "20260319130212")
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct_l2 = open_s3_zarr_array(ct_url, resolution=2)  # L2 = 9.612 um
    arr_ct_l1 = open_s3_zarr_array(ct_url, resolution=1)  # L1 = 4.806 um
    arr_sf_l2 = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_l2.shape))
    Z2, Y2, X2 = (min(int(arr_ct_l2.shape[i]), int(arr_sf_l2.shape[i])) for i in range(3))
    print(f"Opened PHerc1203_2p4um: L2={(Z2, Y2, X2)} (9.612um) | L1_ct={arr_ct_l1.shape} (4.806um)", flush=True)

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    print("Loaded Reader-V4 + Argus-V3 (exact 7.91um native pitch) cleanly!", flush=True)

    # Wide-field L2 slab: 1120 x 1280 x 1280 at 9.612um -> 1056 x 1056 traced = 1.015 x 1.015 cm!
    # At exact 7.91um -> 1280 x 1280 pixels = 1.012 cm x 1.012 cm (room for 3-4 rows x 5-6 letters!)
    slab_D2, slab_H2, slab_W2 = 1120, 1280, 1280
    u_len2, v_len2 = 1056, 1056

    results: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for idx, (tag, zc2, yc2, xc2) in enumerate(TARGETS_L2, 1):
        tu = time.time()
        z0 = max(0, min(Z2 - slab_D2, zc2 - slab_D2 // 2))
        y0 = max(0, min(Y2 - slab_H2, yc2 - slab_H2 // 2))
        x0 = max(0, min(X2 - slab_W2, xc2 - slab_W2 // 2))

        ct_l2_slab = np.asarray(arr_ct_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        sf_l2_slab = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        lz2 = int(np.clip(zc2 - z0, 40, slab_D2 - 41))
        ly2 = int(np.clip(yc2 - y0, 40, slab_H2 - 41))
        lx2 = int(np.clip(xc2 - x0, 40, slab_W2 - 41))

        win = sf_l2_slab[lz2, max(0, ly2 - 24) : min(slab_H2, ly2 + 25), max(0, lx2 - 24) : min(slab_W2, lx2 + 25)]
        if win.size > 0 and int(win.max()) >= 45:
            dy_m, dx_m = np.unravel_index(int(np.argmax(win)), win.shape)
            ly2 = max(0, ly2 - 24) + int(dy_m)
            lx2 = max(0, lx2 - 24) + int(dx_m)

        surf_l2, nrm_l2, _ct_l2, qa = trace_subvoxel_sheet_m7(
            sf_l2_slab, ct_l2_slab, seed_zyx_local=(lz2, ly2, lx2), u_len=u_len2, v_len=v_len2
        )
        flat_l2 = compute_flat_jacobian_mask_m7(surf_l2)
        del ct_l2_slab, sf_l2_slab
        gc.collect()

        # Extract EXACT 7.91um SV17 directly from L1 (4.806um) CT!
        sv17, ct_mid, flat_t = _extract_sv17_exact_7p91um(arr_ct_l1, z0, y0, x0, surf_l2, nrm_l2, flat_l2)
        H, W = ct_mid.shape
        area_cm2 = (H * 7.91e-4) * (W * 7.91e-4)

        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        del sv17
        gc.collect()

        solid_m = flat_t & (ct_mid >= 35)
        if int(solid_m.sum()) < 5000:
            solid_m = np.ones((H, W), dtype=bool)

        r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, solid_m, ct_mid)
        a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, solid_m, ct_mid)
        r4_fp, r4_rp = float(np.percentile(r4_f[solid_m], 99.5)), float(np.percentile(r4_r[solid_m], 99.5))
        r4_med = float(np.median(r4_b[solid_m]))
        a3_med = float(np.median(a3_b[solid_m]))

        cons = 0.5 * r4_b + 0.5 * a3_b
        cons_p995 = float(np.percentile(cons[solid_m], 99.5))
        cons_med = float(np.median(cons[solid_m]))
        r_ra = float(np.corrcoef(r4_b[solid_m].ravel(), a3_b[solid_m].ravel())[0, 1]) if int(solid_m.sum()) > 100 else 0.0
        if not np.isfinite(r_ra):
            r_ra = 0.0

        # Render full-res 2x3 wide-field 1.0 x 1.0 cm proof!
        fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=135)
        lo_ct, hi_ct = np.percentile(ct_mid[solid_m], [2, 98])
        sb_px = int(round(5000.0 / 7.91))  # EXACT 5 mm scale bar!

        axes[0, 0].imshow(ct_mid, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        axes[0, 0].plot([36, 36 + sb_px], [H - 36, H - 36], color="#22c55e", lw=4)
        axes[0, 0].text(36 + sb_px / 2, H - 62, "5 mm (7.91 um/px)", color="#22c55e", ha="center", fontsize=10, fontweight="bold")
        axes[0, 0].set_title(f"{tag} CT ({area_cm2:.2f} cm^2) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}%", fontsize=9, fontweight="bold")

        axes[0, 1].imshow(r4_f, cmap="gray", vmin=0.0, vmax=max(0.55, r4_fp))
        axes[0, 1].set_title(f"Reader-V4 FWD (7.91um) | p995={r4_fp:.3f}", fontsize=9, fontweight="bold")

        axes[0, 2].imshow(r4_r, cmap="gray", vmin=0.0, vmax=max(0.55, r4_rp))
        axes[0, 2].set_title(f"Reader-V4 REV (7.91um) | p995={r4_rp:.3f} | pol={r4_pol:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 0].imshow(a3_b, cmap="gray", vmin=0.0, vmax=max(0.55, a3_p995))
        axes[1, 0].set_title(f"Argus-V3 BEST ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 1].imshow(cons, cmap="gray", vmin=max(0.05, cons_med - 0.05), vmax=max(0.55, cons_p995))
        axes[1, 1].set_title(f"50/50 R4+A3 Consensus | p995={cons_p995:.3f} med={cons_med:.2f} r={r_ra:+.2f}", fontsize=9, fontweight="bold")

        inv = np.clip((cons - cons_med) / max(0.15, cons_p995 - cons_med), 0.0, 1.0)
        axes[1, 2].imshow(1.0 - inv, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, 2].set_title("Inverted Ink View (Black Ink on White)", fontsize=9, fontweight="bold")

        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v17D: PHerc1203 (2.403um/77keV -> EXACT 7.91um WIDE 1.0x1.0 cm) — {tag}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V17D_{tag}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec = {
            "tag": tag, "area_cm2": round(area_cm2, 3), "shape": [H, W], "qa": qa,
            "r4_p995": round(r4_p995, 4), "r4_med": round(r4_med, 4), "r4_pol": round(r4_pol, 4), "r4_dir": r4_dir,
            "a3_p995": round(a3_p995, 4), "a3_med": round(a3_med, 4), "a3_pol": round(a3_pol, 4), "a3_dir": a3_dir,
            "cons_p995": round(cons_p995, 4), "cons_med": round(cons_med, 4), "r_ra": round(r_ra, 4),
            "png": png_p.name, "elapsed_s": round(time.time() - tu, 1),
        }
        results.append(rec)
        thumbs.append((tag, cv2.resize(ct_mid, (320, 320)), cv2.resize(cons, (320, 320)), f"R4={r4_p995:.2f}({r4_pol:+.2f},{r4_dir}) A3={a3_p995:.2f} r={r_ra:+.2f}"))
        print(
            f"  [{idx}/{len(TARGETS_L2)} {tag:15s}] {area_cm2:.2f}cm2 | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | "
            f"R4={r4_p995:.3f}(m={r4_med:.2f},pol={r4_pol:+.2f},{r4_dir}) A3={a3_p995:.3f}({a3_dir}) | r={r_ra:+.2f} | {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    fig_c, ax_c = plt.subplots(len(thumbs), 2, figsize=(11, 3.6 * len(thumbs)), dpi=125)
    for ri, (tag, tct, tco, sub) in enumerate(thumbs):
        lo, hi = np.percentile(tct[tct > 0], [2, 98]) if np.any(tct > 0) else (0, 200)
        ax_c[ri, 0].imshow(tct, cmap="gray", vmin=lo, vmax=hi)
        ax_c[ri, 0].set_title(f"{tag} CT (1.01 x 1.01 cm @ 7.91um)", fontsize=8, fontweight="bold")
        ax_c[ri, 1].imshow(tco, cmap="gray", vmin=max(0.05, float(np.median(tco)) - 0.05), vmax=max(0.55, float(np.percentile(tco, 99.5))))
        ax_c[ri, 1].set_title(sub, fontsize=8, fontweight="bold")
        ax_c[ri, 0].axis("off"); ax_c[ri, 1].axis("off")
    plt.suptitle("TRACK A v17D: PHerc1203 (2.403um / 77keV -> EXACT 7.91um WIDE 1.0x1.0 cm) ALL 6 SHEETS", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig_c.savefig(out_dir / "V17D_PHERC1203_7P9UM_ALL6.png", bbox_inches="tight")
    plt.close(fig_c)

    (out_dir / "V17D_PHERC1203_7P9UM_SUMMARY.json").write_text(
        json.dumps({"results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v17D COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
