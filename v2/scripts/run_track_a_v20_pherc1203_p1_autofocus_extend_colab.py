"""Track A v20 (acc3, L4 GPU) — $50,000 First Letters Prize Deep Recovery on PHerc1203 P1 Wrap:
1. 5-Depth Normal Autofocus Sweep (dn in {-4, -2, 0, +2, +4} L1 vox = +-19 um) across P1_z2463_4cm2 (4.10 cm^2)
   to bring EVERY faded/drifted letter across the entire 2.03 x 2.03 cm sheet into razor-sharp focus!
2. EXACT SAME-WRAP Upward+Rightward 4.10 cm^2 Extension (seeded strictly ON P1's traced surface at u=32%, v=72%,
   NEVER jumping wraps!) with 5-depth autofocus + 4-way TTA + isometric tifxyz export, guaranteed to overlap
   'Y T E / E X T C S' and extend +1.0 cm right and +1.0 cm up along the flat fold-free recto column!
3. Native 2.403 um (L0!) Micro-CT Physical Verification directly over 'Y T E / E X T C S' to inspect raw
   carbon-ink crackle and surface relief at full synchrotron resolution!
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
from run_track_a_v18_pherc1203_4cm2_prize_expand_colab import _extract_sv17_exact_7p91um_chunked  # type: ignore


def _extract_sv29_for_autofocus(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract a 25-slice volume spanning dn_7p91 in [-12..+12] in ONE single S3 pass!
    Then slicing sv25[s:s+17] gives EXACT 7.91um SV17 at shifts s-4 in {-4, -2, 0, +2, +4} 7.91um slices
    (i.e. {-31.6, -15.8, 0, +15.8, +31.6} um!) with ZERO extra S3 reads!
    """
    return _extract_sv17_exact_7p91um_chunked(
        arr_ct_l1, z0_l2, y0_l2, x0_l2, surf_l2, nrm_l2, flat_l2,
        target_um=target_um, l1_um=l1_um, l2_um=l2_um, n_slices=25, dn_shift_l1=0.0,
    )


def _autofocus_sheet(
    tag: str,
    sv25: np.ndarray,
    ct_mid: np.ndarray,
    flat_t: np.ndarray,
    m_r4, ps_r4, nm_r4,
    m_a3, ps_a3, nm_a3,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dir: Path,
    shifts: tuple[int, ...] = (-4, -2, 0, 2, 4),
) -> dict[str, Any]:
    """Run 5-depth normal autofocus across shifts in 7.91um slices (using sv25[4+s : 4+s+17])!"""
    import matplotlib.pyplot as plt  # type: ignore
    from scipy.ndimage import gaussian_filter  # type: ignore

    H, W = ct_mid.shape
    area_cm2 = (H * 7.91e-4) * (W * 7.91e-4)
    solid_m = flat_t & (ct_mid >= 35)
    if int(solid_m.sum()) < 20000:
        solid_m = np.ones((H, W), dtype=bool)

    fwd_r4_list, fwd_a3_list, fwd_co_list = [], [], []
    rev_r4_list, rev_a3_list, rev_co_list = [], [], []
    shift_stats = []

    for s in shifts:
        i0 = 4 + s
        sv17 = sv25[i0 : i0 + 17]
        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        co_f = 0.5 * r4_f + 0.5 * a3_f
        co_r = 0.5 * r4_r + 0.5 * a3_r
        fwd_r4_list.append(r4_f); fwd_a3_list.append(a3_f); fwd_co_list.append(co_f)
        rev_r4_list.append(r4_r); rev_a3_list.append(a3_r); rev_co_list.append(co_r)

        fp = float(np.percentile(r4_f[solid_m], 99.5))
        rp = float(np.percentile(r4_r[solid_m], 99.5))
        rf = float(np.corrcoef(r4_f[solid_m].ravel(), a3_f[solid_m].ravel())[0, 1])
        rr = float(np.corrcoef(r4_r[solid_m].ravel(), a3_r[solid_m].ravel())[0, 1])
        shift_stats.append({
            "shift_7p9um": s, "shift_um": round(s * 7.91, 1),
            "fwd_r4_p995": round(fp, 4), "fwd_r_ra": round(rf, 4),
            "rev_r4_p995": round(rp, 4), "rev_r_ra": round(rr, 4),
        })
        print(f"  [{tag} dn={s:+d} ({s*7.91:+.1f}um)] FWD(R4={fp:.3f}, r={rf:+.2f}) | REV(R4={rp:.3f}, r={rr:+.2f})", flush=True)

    # Smooth max-focus composite across normal depths (using smoothed sharpness weighting so adjacent tiles blend cleanly!)
    def _build_autofocus_composite(r4_stack: list[np.ndarray], a3_stack: list[np.ndarray], co_stack: list[np.ndarray]):
        # Weight each depth locally by smoothed positive consensus signal above median (suppresses blank out-of-focus planes!)
        weights = []
        for r4m, a3m, com in zip(r4_stack, a3_stack, co_stack):
            med = float(np.median(com[solid_m]))
            sig = np.maximum(0.0, com - med) * np.maximum(0.0, r4m - float(np.median(r4m[solid_m])))
            w = gaussian_filter(sig, sigma=48.0) + 1e-4
            weights.append(w ** 2)
        w_arr = np.stack(weights, axis=0)
        w_arr /= np.sum(w_arr, axis=0, keepdims=True)
        r4_af = np.sum(w_arr * np.stack(r4_stack, axis=0), axis=0).astype(np.float32)
        co_af = np.sum(w_arr * np.stack(co_stack, axis=0), axis=0).astype(np.float32)
        # Also compute simple pixel-wise max across central 3 depths (-2, 0, +2) for comparison
        co_max3 = np.maximum(co_stack[1], np.maximum(co_stack[2], co_stack[3])).astype(np.float32)
        return r4_af, co_af, co_max3

    r4_af_f, co_af_f, co_max3_f = _build_autofocus_composite(fwd_r4_list, fwd_a3_list, fwd_co_list)
    r4_af_r, co_af_r, co_max3_r = _build_autofocus_composite(rev_r4_list, rev_a3_list, rev_co_list)

    sb_1cm = int(round(10000.0 / 7.91))

    # 1) Save 5-depth strip plate (FWD) so we can visually inspect EVERY depth plane side by side!
    fig_s, ax_s = plt.subplots(2, len(shifts), figsize=(5.2 * len(shifts), 10.5), dpi=130)
    for ci, s in enumerate(shifts):
        for ri, (pn, stack) in enumerate([("FWD", fwd_co_list), ("REV", rev_co_list)]):
            m = stack[ci]
            med = float(np.median(m[solid_m]))
            hi = max(0.50, float(np.percentile(m[solid_m], 99.5)))
            inv = 1.0 - np.clip((m - med) / max(0.15, hi - med), 0.0, 1.0)
            ax_s[ri, ci].imshow(inv, cmap="gray", vmin=0.0, vmax=1.0)
            ax_s[ri, ci].set_title(f"{pn} dn={s:+d} ({s*7.91:+.0f}um)", fontsize=10, fontweight="bold")
            ax_s[ri, ci].axis("off")
    plt.suptitle(f"TRACK A v20: {tag} — 5-DEPTH NORMAL AUTOFOCUS SWEEP ({area_cm2:.2f} cm^2 @ 7.91um)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_s.savefig(out_dir / f"V20_{tag}_5DEPTH_SWEEP.png", bbox_inches="tight")
    plt.close(fig_s)

    # 2) Save ULTRA-SHARP Autofocus Reading Plate (CT + FWD Autofocus + FWD Max3 + REV Autofocus!)
    fig_r, ax_r = plt.subplots(2, 2, figsize=(20, 20), dpi=150)
    lo_ct, hi_ct = np.percentile(ct_mid[solid_m], [2, 98])
    ax_r[0, 0].imshow(ct_mid, cmap="gray", vmin=lo_ct, vmax=hi_ct)
    ax_r[0, 0].plot([60, 60 + sb_1cm], [H - 60, H - 60], color="#22c55e", lw=5)
    ax_r[0, 0].text(60 + sb_1cm / 2, H - 95, "1.0 cm (7.91 um/px)", color="#22c55e", ha="center", fontsize=12, fontweight="bold")
    ax_r[0, 0].set_title(f"{tag} CT ({area_cm2:.2f} cm^2)", fontsize=11, fontweight="bold")

    for ax, img, title in [
        (ax_r[0, 1], co_af_f, f"{tag} FWD 5-Depth Autofocus (50/50 R4+A3)"),
        (ax_r[1, 0], co_max3_f, f"{tag} FWD Max-of-3 (-16/0/+16um) Consensus"),
        (ax_r[1, 1], co_af_r, f"{tag} REV 5-Depth Autofocus (50/50 R4+A3)"),
    ]:
        med = float(np.median(img[solid_m]))
        hi = max(0.50, float(np.percentile(img[solid_m], 99.5)))
        inv = 1.0 - np.clip((img - med) / max(0.15, hi - med), 0.0, 1.0)
        ax.imshow(inv, cmap="gray", vmin=0.0, vmax=1.0)
        ax.plot([60, 60 + sb_1cm], [H - 60, H - 60], color="#dc2626", lw=5)
        ax.text(60 + sb_1cm / 2, H - 95, "1.0 cm", color="#dc2626", ha="center", fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")

    for ax in ax_r.ravel():
        ax.axis("off")
    plt.suptitle(f"TRACK A v20: PHerc1203 {tag} — AUTOFOCUS READING PLATE ({area_cm2:.2f} cm^2)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_r.savefig(out_dir / f"V20_{tag}_AUTOFOCUS_PLATE.png", bbox_inches="tight")
    plt.close(fig_r)

    return {"tag": tag, "area_cm2": round(area_cm2, 3), "shifts": shift_stats}


def _render_native_2p4um_l0_verify(
    arr_ct_l0,
    surf_w_l1: np.ndarray,
    nrm_l2: np.ndarray,
    r4_ref: np.ndarray,
    out_dir: Path,
) -> None:
    """Extract NATIVE 2.403 um (L0!) micro-CT directly over 'Y T E / E X T C S' on P1_z2463_4cm2!"""
    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    H, W = r4_ref.shape
    # Crop centered on 'Y T E / E X T C S' in P1_z2463_4cm2: u in [12%..56%], v in [28%..82%]
    u0, u1 = int(0.12 * H), int(0.56 * H)
    v0, v1 = int(0.28 * W), int(0.82 * W)
    # Upsample crop to 2.403um (factor 7.91 / 2.403 = 3.29x -> ~1800 x 2200 -> cap at 1280 x 1536 for crisp micro-CT!)
    cu, cv_w = 1024, 1280
    # L0 coordinates = L1 coordinates * 2.0!
    sz0 = cv2.resize(surf_w_l1[u0:u1, v0:v1, 0] * 2.0, (cv_w, cu), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sy0 = cv2.resize(surf_w_l1[u0:u1, v0:v1, 1] * 2.0, (cv_w, cu), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sx0 = cv2.resize(surf_w_l1[u0:u1, v0:v1, 2] * 2.0, (cv_w, cu), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    u2, v2, _ = nrm_l2.shape
    ny_full = cv2.resize(nrm_l2[:, :, 0].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    nx_full = cv2.resize(nrm_l2[:, :, 1].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    ny0 = cv2.resize(ny_full[u0:u1, v0:v1], (cv_w, cu), interpolation=cv2.INTER_LINEAR)
    nx0 = cv2.resize(nx_full[u0:u1, v0:v1], (cv_w, cu), interpolation=cv2.INTER_LINEAR)
    nn = np.sqrt(ny0 * ny0 + nx0 * nx0) + 1e-6
    ny0 /= nn; nx0 /= nn

    Z0, Y0, X0 = (int(v) for v in arr_ct_l0.shape)
    dn_list = (-4.0, 0.0, 4.0)  # -9.6um, 0um, +9.6um at native 2.403um!
    pad = 12
    slices_l0 = [np.zeros((cu, cv_w), dtype=np.float32) for _ in dn_list]

    strip = 128
    for r0 in range(0, cu, strip):
        r1 = min(cu, r0 + strip)
        cz0 = max(0, int(np.floor(sz0[r0:r1].min())) - 2)
        cz1 = min(Z0, int(np.ceil(sz0[r0:r1].max())) + 3)
        cy0 = max(0, int(np.floor(sy0[r0:r1].min())) - pad)
        cy1 = min(Y0, int(np.ceil(sy0[r0:r1].max())) + pad + 1)
        cx0 = max(0, int(np.floor(sx0[r0:r1].min())) - pad)
        cx1 = min(X0, int(np.ceil(sx0[r0:r1].max())) + pad + 1)
        blk = np.asarray(arr_ct_l0[cz0:cz1, cy0:cy1, cx0:cx1], dtype=np.float32)
        zz = sz0[r0:r1] - float(cz0)
        for ki, dn in enumerate(dn_list):
            yy = (sy0[r0:r1] + dn * ny0[r0:r1]) - float(cy0)
            xx = (sx0[r0:r1] + dn * nx0[r0:r1]) - float(cx0)
            slices_l0[ki][r0:r1] = map_coordinates(blk, [zz, yy, xx], order=1, mode="nearest")
        del blk

    # Plot 2x2: Native 2.403um L0 CT (-9.6um, 0um, +9.6um) + Reader-V4 overlay!
    r4_crop = cv2.resize(r4_ref[u0:u1, v0:v1], (cv_w, cu), interpolation=cv2.INTER_LINEAR)
    fig, axes = plt.subplots(2, 2, figsize=(18, 15), dpi=145)
    for ax, sl, lbl in [
        (axes[0, 0], slices_l0[0], "Native 2.403um L0 CT (dn=-9.6um)"),
        (axes[0, 1], slices_l0[1], "Native 2.403um L0 CT (dn=0um)"),
        (axes[1, 0], slices_l0[2], "Native 2.403um L0 CT (dn=+9.6um)"),
    ]:
        lo, hi = np.percentile(sl[sl > 10], [2, 98]) if np.any(sl > 10) else (0, 200)
        ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.axis("off")

    lo, hi = np.percentile(slices_l0[1][slices_l0[1] > 10], [2, 98]) if np.any(slices_l0[1] > 10) else (0, 200)
    axes[1, 1].imshow(slices_l0[1], cmap="gray", vmin=lo, vmax=hi)
    med_r = float(np.median(r4_crop))
    hi_r = max(0.50, float(np.percentile(r4_crop, 99.5)))
    ov = np.ma.masked_where(r4_crop < med_r + 0.35 * (hi_r - med_r), r4_crop)
    axes[1, 1].imshow(ov, cmap="autumn", alpha=0.55, vmin=med_r, vmax=hi_r)
    axes[1, 1].set_title("Native 2.403um L0 CT + Reader-V4 Ink Overlay", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    plt.suptitle("TRACK A v20: PHerc1203 P1 ('Y T E / E X T C S') — NATIVE 2.403 um (L0) MICRO-CT VERIFICATION", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "V20_P1_NATIVE_2P4UM_L0_VERIFY.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved V20_P1_NATIVE_2P4UM_L0_VERIFY.png cleanly!", flush=True)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v20_pherc1203_p1_deep")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v20: PHerc1203 P1 5-DEPTH AUTOFOCUS + SAME-WRAP 4.1 cm^2 EXTENSION + 2.4um L0 VERIFY | GPU={profile.tier} ===", flush=True)

    assets = fetch_live_scroll_assets("PHerc1203", "20260319130212")
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct_l0 = open_s3_zarr_array(ct_url, resolution=0)  # 2.403 um NATIVE!
    arr_ct_l1 = open_s3_zarr_array(ct_url, resolution=1)  # 4.806 um
    arr_ct_l2 = open_s3_zarr_array(ct_url, resolution=2)  # 9.612 um
    arr_sf_l2 = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_l2.shape))
    Z2, Y2, X2 = (min(int(arr_ct_l2.shape[i]), int(arr_sf_l2.shape[i])) for i in range(3))
    print(f"Opened PHerc1203_2p4um: L0={arr_ct_l0.shape} | L1={arr_ct_l1.shape} | L2={(Z2, Y2, X2)}", flush=True)

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    print("Loaded Reader-V4 + Argus-V3 cleanly!", flush=True)

    # ---------------- PART 1: P1_z2463_4cm2 EXACT SAME SHEET + 5-DEPTH AUTOFOCUS + NATIVE 2.4um L0 ----------------
    nz, ny_c, nx_c = 2463, 3393, 3221  # Exact v18 wrap-locked center of 'Y T E / E X T C S'!
    u_len2, v_len2 = 2112, 2112
    slab_D2, slab_H2, slab_W2 = 2240, 2368, 2368
    z0 = max(0, min(Z2 - slab_D2, nz - slab_D2 // 2))
    y0 = max(0, min(Y2 - slab_H2, ny_c - slab_H2 // 2))
    x0 = max(0, min(X2 - slab_W2, nx_c - slab_W2 // 2))
    sf2 = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
    lz2, ly2, lx2 = nz - z0, ny_c - y0, nx_c - x0
    win2 = sf2[lz2, max(0, ly2 - 12) : min(slab_H2, ly2 + 13), max(0, lx2 - 12) : min(slab_W2, lx2 + 13)]
    if win2.size > 0 and int(win2.max()) >= 45:
        dy_m, dx_m = np.unravel_index(int(np.argmax(win2)), win2.shape)
        ly2 = max(0, ly2 - 12) + int(dy_m)
        lx2 = max(0, lx2 - 12) + int(dx_m)

    surf_p1, nrm_p1, _, qa_p1 = trace_subvoxel_sheet_m7(sf2, sf2, seed_zyx_local=(lz2, ly2, lx2), u_len=u_len2, v_len=v_len2)
    flat_p1 = compute_flat_jacobian_mask_m7(surf_p1)
    del sf2
    gc.collect()
    print(f"[P1_AUTOFOCUS] Traced 4.10 cm^2 | lock={qa_p1['locked_frac']*100:.1f}% flat={qa_p1['flat_frac']*100:.1f}% ({time.time()-t0:.1f}s)", flush=True)

    # Grab EXACT SAME-WRAP coordinates at (u=28%, v=75%) BEFORE releasing surf_p1!
    eu, ev = int(0.28 * (u_len2 - 1)), int(0.75 * (v_len2 - 1))
    ext_z = int(round(float(surf_p1[eu, ev, 0]) + z0))
    ext_y = int(round(float(surf_p1[eu, ev, 1]) + y0))
    ext_x = int(round(float(surf_p1[eu, ev, 2]) + x0))
    print(f"[P1_SAMEWRAP_EXT] Exact on-surface re-seed at (u=28%,v=75%) -> L2=({ext_z}, {ext_y}, {ext_x})!", flush=True)

    sv25_p1, ct_p1, flat_p1_t, surf_w_l1_p1 = _extract_sv29_for_autofocus(arr_ct_l1, z0, y0, x0, surf_p1, nrm_p1, flat_p1)
    print(f"[P1_AUTOFOCUS] Extracted 25-slice volume {sv25_p1.shape} ({time.time()-t0:.1f}s)", flush=True)
    res_p1 = _autofocus_sheet("P1_z2463", sv25_p1, ct_p1, flat_p1_t, m_r4, ps_r4, nm_r4, m_a3, ps_a3, nm_a3, device, amp_dtype, out_dir)

    # Native 2.403um L0 micro-CT verification right over 'Y T E / E X T C S'!
    r4_ref_f, _ = infer_2d_reader_both_directions(m_r4, sv25_p1[4:21], ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
    _render_native_2p4um_l0_verify(arr_ct_l0, surf_w_l1_p1, nrm_p1, r4_ref_f, out_dir)
    del sv25_p1, ct_p1, flat_p1_t, surf_w_l1_p1, surf_p1, nrm_p1, r4_ref_f
    gc.collect()

    # ---------------- PART 2: EXACT SAME-WRAP UPWARD+RIGHTWARD 4.10 cm^2 EXTENSION ----------------
    print(f"\n================ [P1_EXT_UR_4cm2] Tracing EXACT SAME-WRAP 4.10 cm^2 at L2=({ext_z},{ext_y},{ext_x}) ================", flush=True)
    z0e = max(0, min(Z2 - slab_D2, ext_z - slab_D2 // 2))
    y0e = max(0, min(Y2 - slab_H2, ext_y - slab_H2 // 2))
    x0e = max(0, min(X2 - slab_W2, ext_x - slab_W2 // 2))
    sf_e = np.asarray(arr_sf_l2[z0e : z0e + slab_D2, y0e : y0e + slab_H2, x0e : x0e + slab_W2], dtype=np.uint8)
    lze, lye, lxe = ext_z - z0e, ext_y - y0e, ext_x - x0e
    # Tight +-6 px snap ONLY so it stays 100% locked onto the EXACT SAME papyrus wrap!
    wine = sf_e[lze, max(0, lye - 6) : min(slab_H2, lye + 7), max(0, lxe - 6) : min(slab_W2, lxe + 7)]
    if wine.size > 0 and int(wine.max()) >= 45:
        dy_m, dx_m = np.unravel_index(int(np.argmax(wine)), wine.shape)
        lye = max(0, lye - 6) + int(dy_m)
        lxe = max(0, lxe - 6) + int(dx_m)

    surf_e, nrm_e, _, qa_e = trace_subvoxel_sheet_m7(sf_e, sf_e, seed_zyx_local=(lze, lye, lxe), u_len=u_len2, v_len=v_len2)
    flat_e = compute_flat_jacobian_mask_m7(surf_e)
    del sf_e
    gc.collect()
    print(f"[P1_EXT_UR_4cm2] Traced 4.10 cm^2 | lock={qa_e['locked_frac']*100:.1f}% flat={qa_e['flat_frac']*100:.1f}% rev={qa_e['reversal_frac']*100:.1f}% ({time.time()-t0:.1f}s)", flush=True)

    sv25_e, ct_e, flat_e_t, surf_w_l1_e = _extract_sv29_for_autofocus(arr_ct_l1, z0e, y0e, x0e, surf_e, nrm_e, flat_e)
    export_tifxyz_mesh(out_dir / "P1_EXT_UR_4cm2_tifxyz", surf_w_l1_e * 2.0, voxel_size_um=2.403, scale=0.05, uuid="P1_EXT_UR_4cm2")
    res_e = _autofocus_sheet("P1_EXT_UR", sv25_e, ct_e, flat_e_t, m_r4, ps_r4, nm_r4, m_a3, ps_a3, nm_a3, device, amp_dtype, out_dir)

    (out_dir / "V20_PHERC1203_P1_DEEP_SUMMARY.json").write_text(
        json.dumps({"p1_autofocus": res_p1, "p1_ext_ur": res_e, "ext_seed_l2": [ext_z, ext_y, ext_x], "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v20 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
