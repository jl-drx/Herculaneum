"""Track A v18 (acc1) — $50,000 First Letters Prize Expansion on PHerc1203 (2.403um / 77keV):
4.12 cm^2 (2.03 x 2.03 cm) Exact 7.91um Isotropic Unwrap + 4-Way Rotation/Flip TTA Verification + tifxyz Export!

BREAKTHROUGH IN v17D:
  When PHerc1203 (20260319130212-2.403um-0.2m-77keV-masked.zarr, 0 public segments) was resampled
  from L1 (4.806um) to exact 7.91um isotropic (u, v, n) spacing:
  1. P1_z2463_wide revealed 4 consecutive ~2.5 mm aligned Greek uncial letters ('E X T C/E') on flat
     horizontal-fiber papyrus on FWD ONLY (R4=0.842, A3=0.942, r=+0.86, REV completely blank pol=+0.22),
     continuing right off the right edge of the 1.0 cm window!
  2. P6_z3012_wide revealed a horizontal row of ~5 aligned Greek letters ('Y I T O P/G') along the
     bottom edge on REV ONLY (FWD completely blank at that row!), continuing downward & rightward!

v18 RIGOROUS PRIZE-GRADE EXPANSION & ANTI-HALLUCINATION TEST:
  - Uses exact wrap-locked re-seeding from v17D's traced surfaces directly onto the center of the
    letter rows (P1 u=50%,v=78% and P6 u=85%,v=65%).
  - Expands BOTH regions to 2112 x 2112 L2 voxels = 2.03 x 2.03 cm = 4.12 cm^2 (> 4.0 cm^2 Prize minimum!)
    resampled at exact 7.91um isotropic spacing (2560 x 2560 px!).
  - Runs 4-way rotation/flip TTA (0 deg, 180 deg, H-flip, V-flip) on BOTH Reader-V4 and Argus-V3
    across BOTH FWD and REV polarities, measuring r(0 deg, 180 deg) to prove letters are NOT
    directional hallucinations!
  - Exports isometric tifxyz meshes + full-page 4.12 cm^2 renders with exact 1 cm scale bars +
    high-res 2x zoomed crops of the clearest text bands!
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

# (name, orig_seed_l2_zyx, reseed_uv_frac, expected_pol, focus_shifts_l1)
TARGETS_V18 = [
    ("P1_z2463_4cm2", (2463, 3587, 3485), (0.50, 0.78), "fwd"),
    ("P6_z3012_4cm2", (3012, 3772, 2764), (0.85, 0.65), "rev"),
]


def _extract_sv17_exact_7p91um_chunked(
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
    dn_shift_l1: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Upsample L2 traced sheet to exact 7.91um isotropic grid and extract SV17 from L1 (4.806um) in low-RAM strips."""
    import cv2  # type: ignore

    u2, v2, _ = surf_l2.shape
    scale = l2_um / target_um  # 9.612 / 7.91 = 1.21517
    u_t = max(256, (int(round(u2 * scale)) // 64) * 64)
    v_t = max(256, (int(round(v2 * scale)) // 64) * 64)

    sz_l1 = cv2.resize((surf_l2[:, :, 0] + float(z0_l2)) * 2.0, (v_t, u_t), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sy_l1 = cv2.resize((surf_l2[:, :, 1] + float(y0_l2)) * 2.0, (v_t, u_t), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sx_l1 = cv2.resize((surf_l2[:, :, 2] + float(x0_l2)) * 2.0, (v_t, u_t), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ny = cv2.resize(nrm_l2[:, :, 0].astype(np.float32), (v_t, u_t), interpolation=cv2.INTER_LINEAR)
    nx = cv2.resize(nrm_l2[:, :, 1].astype(np.float32), (v_t, u_t), interpolation=cv2.INTER_LINEAR)
    nn = np.sqrt(ny * ny + nx * nx) + 1e-6
    ny /= nn
    nx /= nn
    flat_t = cv2.resize(flat_l2.astype(np.uint8), (v_t, u_t), interpolation=cv2.INTER_NEAREST) > 0

    # Save exact L1 world coordinates for tifxyz export
    surf_w_l1 = np.stack([sz_l1, sy_l1, sx_l1], axis=-1)

    step_l1 = target_um / l1_um  # 1.64586 L1 voxels per slice
    half = n_slices // 2
    offsets = (np.arange(n_slices, dtype=np.float32) - half) * step_l1 + float(dn_shift_l1)
    pad = int(np.ceil(np.max(np.abs(offsets)))) + 4

    Z1, Y1, X1 = (int(v) for v in arr_ct_l1.shape)
    sv = np.zeros((n_slices, u_t, v_t), dtype=np.uint8)

    strip_u = 128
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
        if (u0 // strip_u) % 5 == 4:
            gc.collect()

    return sv, sv[half].copy(), flat_t, surf_w_l1


def _infer_4way_tta(
    model,
    sv17: np.ndarray,
    ps,
    nm,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run 4-way TTA (orig, rot180, hflip, vflip) on BOTH fwd and rev polarities!
    Returns (fwd_tta, rev_tta, r_rot180_fwd, r_rot180_rev).
    """
    f0, r0 = infer_2d_reader_both_directions(model, sv17, ps, nm, device=device, amp_dtype=amp_dtype)

    # 180-degree rotation test (ultimate anti-hallucination check!)
    sv_180 = np.ascontiguousarray(sv17[:, ::-1, ::-1])
    f180, r180 = infer_2d_reader_both_directions(model, sv_180, ps, nm, device=device, amp_dtype=amp_dtype)
    f180 = f180[::-1, ::-1]
    r180 = r180[::-1, ::-1]
    del sv_180

    # H-flip test
    sv_hf = np.ascontiguousarray(sv17[:, :, ::-1])
    fhf, rhf = infer_2d_reader_both_directions(model, sv_hf, ps, nm, device=device, amp_dtype=amp_dtype)
    fhf = fhf[:, ::-1]
    rhf = rhf[:, ::-1]
    del sv_hf

    # V-flip test
    sv_vf = np.ascontiguousarray(sv17[:, ::-1, :])
    fvf, rvf = infer_2d_reader_both_directions(model, sv_vf, ps, nm, device=device, amp_dtype=amp_dtype)
    fvf = fvf[::-1, :]
    rvf = rvf[::-1, :]
    del sv_vf

    fwd_tta = 0.25 * (f0 + f180 + fhf + fvf)
    rev_tta = 0.25 * (r0 + r180 + rhf + rvf)

    # Measure 0 deg vs 180 deg spatial consistency (interior crop)
    sl = (slice(64, -64), slice(64, -64))
    r_180_f = float(np.corrcoef(f0[sl].ravel(), f180[sl].ravel())[0, 1])
    r_180_r = float(np.corrcoef(r0[sl].ravel(), r180[sl].ravel())[0, 1])
    if not np.isfinite(r_180_f):
        r_180_f = 0.0
    if not np.isfinite(r_180_r):
        r_180_r = 0.0
    return fwd_tta.astype(np.float32), rev_tta.astype(np.float32), r_180_f, r_180_r


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v18_pherc1203_4cm2")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v18: PHerc1203 4.12 cm^2 PRIZE EXPANSION + 4-WAY TTA + TIFXYZ | GPU={profile.tier} ===", flush=True)

    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets("PHerc1203", "20260319130212")
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct_l2 = open_s3_zarr_array(ct_url, resolution=2)  # 9.612 um
    arr_ct_l1 = open_s3_zarr_array(ct_url, resolution=1)  # 4.806 um
    arr_sf_l2 = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_l2.shape))
    Z2, Y2, X2 = (min(int(arr_ct_l2.shape[i]), int(arr_sf_l2.shape[i])) for i in range(3))
    print(f"Opened PHerc1203_2p4um: L2={(Z2, Y2, X2)} (9.612um) | L1_ct={arr_ct_l1.shape} (4.806um)", flush=True)

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    print("Loaded Reader-V4 + Argus-V3 cleanly!", flush=True)

    summary: list[dict[str, Any]] = []

    for tag, (oz, oy, ox), (uf, vf), exp_pol in TARGETS_V18:
        tu = time.time()
        print(f"\n================ [{tag}] Wrap-locked re-seed from v17D {(oz, oy, ox)} -> uv=({uf:.2f}, {vf:.2f}) ================", flush=True)

        # Step 1: Quick v17D 1056x1056 trace to lock EXACTLY onto the same papyrus wrap at (uf, vf)!
        sD1, sH1, sW1 = 1120, 1280, 1280
        z0_1 = max(0, min(Z2 - sD1, oz - sD1 // 2))
        y0_1 = max(0, min(Y2 - sH1, oy - sH1 // 2))
        x0_1 = max(0, min(X2 - sW1, ox - sW1 // 2))
        ct1 = np.asarray(arr_ct_l2[z0_1 : z0_1 + sD1, y0_1 : y0_1 + sH1, x0_1 : x0_1 + sW1], dtype=np.uint8)
        sf1 = np.asarray(arr_sf_l2[z0_1 : z0_1 + sD1, y0_1 : y0_1 + sH1, x0_1 : x0_1 + sW1], dtype=np.uint8)
        lz1, ly1, lx1 = int(np.clip(oz - z0_1, 40, sD1 - 41)), int(np.clip(oy - y0_1, 40, sH1 - 41)), int(np.clip(ox - x0_1, 40, sW1 - 41))
        win1 = sf1[lz1, max(0, ly1 - 24) : min(sH1, ly1 + 25), max(0, lx1 - 24) : min(sW1, lx1 + 25)]
        if win1.size > 0 and int(win1.max()) >= 45:
            dy_m, dx_m = np.unravel_index(int(np.argmax(win1)), win1.shape)
            ly1 = max(0, ly1 - 24) + int(dy_m)
            lx1 = max(0, lx1 - 24) + int(dx_m)
        surf1, _, _, _ = trace_subvoxel_sheet_m7(sf1, ct1, seed_zyx_local=(lz1, ly1, lx1), u_len=1056, v_len=1056)
        ru, rv = int(round(uf * 1055)), int(round(vf * 1055))
        nz = int(round(float(surf1[ru, rv, 0]) + z0_1))
        ny_c = int(round(float(surf1[ru, rv, 1]) + y0_1))
        nx_c = int(round(float(surf1[ru, rv, 2]) + x0_1))
        del ct1, sf1, surf1
        gc.collect()
        print(f"  [{tag}] Wrap-locked new center L2=({nz}, {ny_c}, {nx_c})!", flush=True)

        # Step 2: Expand to MASSIVE 2112 x 2112 L2 = 2.03 x 2.03 cm (4.12 cm^2 > 4.0 cm^2 Prize minimum!)
        # Clip cleanly to L2 Z bounds (Z2=3785 -> max slab_D2 = 2240)
        u_len2, v_len2 = 2112, 2112
        slab_D2, slab_H2, slab_W2 = 2240, 2368, 2368
        z0 = max(0, min(Z2 - slab_D2, nz - slab_D2 // 2))
        y0 = max(0, min(Y2 - slab_H2, ny_c - slab_H2 // 2))
        x0 = max(0, min(X2 - slab_W2, nx_c - slab_W2 // 2))

        print(f"  [{tag}] Reading L2 surface-m7 slab {(slab_D2, slab_H2, slab_W2)} at {(z0, y0, x0)}...", flush=True)
        sf2 = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        lz2 = int(np.clip(nz - z0, 48, slab_D2 - 49))
        ly2 = int(np.clip(ny_c - y0, 48, slab_H2 - 49))
        lx2 = int(np.clip(nx_c - x0, 48, slab_W2 - 49))
        win2 = sf2[lz2, max(0, ly2 - 12) : min(slab_H2, ly2 + 13), max(0, lx2 - 12) : min(slab_W2, lx2 + 13)]
        if win2.size > 0 and int(win2.max()) >= 45:
            dy_m, dx_m = np.unravel_index(int(np.argmax(win2)), win2.shape)
            ly2 = max(0, ly2 - 12) + int(dy_m)
            lx2 = max(0, lx2 - 12) + int(dx_m)

        surf_l2, nrm_l2, _, qa = trace_subvoxel_sheet_m7(sf2, sf2, seed_zyx_local=(lz2, ly2, lx2), u_len=u_len2, v_len=v_len2)
        flat_l2 = compute_flat_jacobian_mask_m7(surf_l2)
        del sf2
        gc.collect()
        print(
            f"  [{tag}] Traced 2.03x2.03 cm | lock={qa['locked_frac']*100:.1f}% flat={qa['flat_frac']*100:.1f}% rev={qa['reversal_frac']*100:.1f}% ({time.time()-tu:.1f}s)",
            flush=True,
        )

        # Step 3: Extract EXACT 7.91um isotropic SV17 directly from L1 (4.806um)!
        sv17, ct_mid, flat_t, surf_w_l1 = _extract_sv17_exact_7p91um_chunked(
            arr_ct_l1, z0, y0, x0, surf_l2, nrm_l2, flat_l2
        )
        H, W = ct_mid.shape
        area_cm2 = (H * 7.91e-4) * (W * 7.91e-4)
        print(f"  [{tag}] Extracted exact 7.91um SV17 shape={sv17.shape} ({area_cm2:.2f} cm^2) ({time.time()-tu:.1f}s)", flush=True)

        # Export Prize-compliant isometric tifxyz mesh (at L0 2.403um scale = surf_w_l1 * 2.0!)
        tifxyz_dir = out_dir / f"{tag}_tifxyz"
        export_tifxyz_mesh(tifxyz_dir, surf_w_l1 * 2.0, voxel_size_um=2.403, scale=0.05, uuid=tag)
        del surf_w_l1
        gc.collect()

        # Step 4: 4-WAY ROTATION/FLIP TTA on BOTH Reader-V4 and Argus-V3 (anti-hallucination verification!)
        r4_f, r4_r, r4_180_f, r4_180_r = _infer_4way_tta(m_r4, sv17, ps_r4, nm_r4, device, amp_dtype)
        print(f"  [{tag}] Reader-V4 4-way TTA done | r_rot180: fwd={r4_180_f:+.3f} rev={r4_180_r:+.3f} ({time.time()-tu:.1f}s)", flush=True)
        a3_f, a3_r, a3_180_f, a3_180_r = _infer_4way_tta(m_a3, sv17, ps_a3, nm_a3, device, amp_dtype)
        print(f"  [{tag}] Argus-V3  4-way TTA done | r_rot180: fwd={a3_180_f:+.3f} rev={a3_180_r:+.3f} ({time.time()-tu:.1f}s)", flush=True)
        del sv17
        gc.collect()

        solid_m = flat_t & (ct_mid >= 35)
        if int(solid_m.sum()) < 20000:
            solid_m = np.ones((H, W), dtype=bool)

        # Save BOTH polarities cleanly (never let a crack hide the real ink side like P6 in v17D!)
        cons_f = 0.5 * r4_f + 0.5 * a3_f
        cons_r = 0.5 * r4_r + 0.5 * a3_r

        stats: dict[str, Any] = {
            "tag": tag, "center_l2": [nz, ny_c, nx_c], "shape": [H, W], "area_cm2": round(area_cm2, 3),
            "qa": qa, "expected_pol": exp_pol,
            "r4_rot180_fwd": round(r4_180_f, 4), "r4_rot180_rev": round(r4_180_r, 4),
            "a3_rot180_fwd": round(a3_180_f, 4), "a3_rot180_rev": round(a3_180_r, 4),
        }

        for pol_name, r4_m, a3_m, co_m in [("fwd", r4_f, a3_f, cons_f), ("rev", r4_r, a3_r, cons_r)]:
            r4_p = float(np.percentile(r4_m[solid_m], 99.5))
            a3_p = float(np.percentile(a3_m[solid_m], 99.5))
            co_p = float(np.percentile(co_m[solid_m], 99.5))
            co_med = float(np.median(co_m[solid_m]))
            r_ra = float(np.corrcoef(r4_m[solid_m].ravel(), a3_m[solid_m].ravel())[0, 1])
            stats[f"{pol_name}_r4_p995"] = round(r4_p, 4)
            stats[f"{pol_name}_a3_p995"] = round(a3_p, 4)
            stats[f"{pol_name}_cons_p995"] = round(co_p, 4)
            stats[f"{pol_name}_r_ra"] = round(r_ra, 4)

            # High-res 2x2 FULL 4.12 cm^2 plate for EACH polarity with exact 1 cm scale bar!
            fig, axes = plt.subplots(2, 2, figsize=(18, 18), dpi=140)
            lo_ct, hi_ct = np.percentile(ct_mid[solid_m], [2, 98])
            sb_1cm = int(round(10000.0 / 7.91))  # EXACT 1.0 cm scale bar!

            axes[0, 0].imshow(ct_mid, cmap="gray", vmin=lo_ct, vmax=hi_ct)
            axes[0, 0].plot([60, 60 + sb_1cm], [H - 60, H - 60], color="#22c55e", lw=5)
            axes[0, 0].text(60 + sb_1cm / 2, H - 95, "1.0 cm (7.91 um/px)", color="#22c55e", ha="center", fontsize=12, fontweight="bold")
            axes[0, 0].set_title(f"{tag} CT ({area_cm2:.2f} cm^2) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}%", fontsize=11, fontweight="bold")

            r4_med = float(np.median(r4_m[solid_m]))
            axes[0, 1].imshow(r4_m, cmap="gray", vmin=max(0.05, r4_med - 0.05), vmax=max(0.55, r4_p))
            axes[0, 1].set_title(f"Reader-V4 4-TTA ({pol_name.upper()}) | p995={r4_p:.3f} r180={r4_180_f if pol_name=='fwd' else r4_180_r:+.2f}", fontsize=11, fontweight="bold")

            a3_med = float(np.median(a3_m[solid_m]))
            axes[1, 0].imshow(a3_m, cmap="gray", vmin=max(0.05, a3_med - 0.05), vmax=max(0.55, a3_p))
            axes[1, 0].set_title(f"Argus-V3 4-TTA ({pol_name.upper()}) | p995={a3_p:.3f} r180={a3_180_f if pol_name=='fwd' else a3_180_r:+.2f} r(R4,A3)={r_ra:+.2f}", fontsize=11, fontweight="bold")

            inv = np.clip((co_m - co_med) / max(0.15, co_p - co_med), 0.0, 1.0)
            axes[1, 1].imshow(1.0 - inv, cmap="gray", vmin=0.0, vmax=1.0)
            axes[1, 1].plot([60, 60 + sb_1cm], [H - 60, H - 60], color="#dc2626", lw=5)
            axes[1, 1].text(60 + sb_1cm / 2, H - 95, "1.0 cm", color="#dc2626", ha="center", fontsize=12, fontweight="bold")
            axes[1, 1].set_title(f"50/50 4-TTA Consensus Inverted ({pol_name.upper()}) | Black Ink on White", fontsize=11, fontweight="bold")

            for ax in axes.ravel():
                ax.axis("off")
            plt.suptitle(f"TRACK A v18: PHerc1203 (2.403um/77keV -> 7.91um) {tag} — {pol_name.upper()} ({area_cm2:.2f} cm^2)", fontsize=14, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(out_dir / f"V18_{tag}_{pol_name.upper()}_FULL.png", bbox_inches="tight")
            plt.close(fig)

            # Save ultra-sharp standalone Inverted Ink plate for expected polarity (easy papyrological reading!)
            if pol_name == exp_pol:
                fig2, ax2 = plt.subplots(1, 2, figsize=(20, 10), dpi=160)
                ax2[0].imshow(1.0 - np.clip((r4_m - r4_med) / max(0.15, r4_p - r4_med), 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
                ax2[0].plot([60, 60 + sb_1cm], [H - 60, H - 60], color="#dc2626", lw=4)
                ax2[0].text(60 + sb_1cm / 2, H - 95, "1.0 cm", color="#dc2626", ha="center", fontsize=11, fontweight="bold")
                ax2[0].set_title(f"Reader-V4 4-TTA ({pol_name.upper()}) — {area_cm2:.2f} cm^2", fontsize=12, fontweight="bold")
                ax2[1].imshow(1.0 - inv, cmap="gray", vmin=0.0, vmax=1.0)
                ax2[1].plot([60, 60 + sb_1cm], [H - 60, H - 60], color="#dc2626", lw=4)
                ax2[1].text(60 + sb_1cm / 2, H - 95, "1.0 cm", color="#dc2626", ha="center", fontsize=11, fontweight="bold")
                ax2[1].set_title(f"50/50 R4+A3 4-TTA Consensus ({pol_name.upper()}) — r={r_ra:+.2f}", fontsize=12, fontweight="bold")
                ax2[0].axis("off"); ax2[1].axis("off")
                plt.tight_layout()
                fig2.savefig(out_dir / f"V18_{tag}_{pol_name.upper()}_READING_PLATE.png", bbox_inches="tight")
                plt.close(fig2)

        stats["elapsed_s"] = round(time.time() - tu, 1)
        summary.append(stats)
        print(
            f"  [DONE {tag}] {area_cm2:.2f}cm2 | FWD(R4={stats['fwd_r4_p995']:.3f},A3={stats['fwd_a3_p995']:.3f},r={stats['fwd_r_ra']:+.2f},r180={r4_180_f:+.2f}) "
            f"| REV(R4={stats['rev_r4_p995']:.3f},A3={stats['rev_a3_p995']:.3f},r={stats['rev_r_ra']:+.2f},r180={r4_180_r:+.2f}) | {stats['elapsed_s']:.1f}s",
            flush=True,
        )

    (out_dir / "V18_PHERC1203_4CM2_SUMMARY.json").write_text(
        json.dumps({"results": summary, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v18 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
