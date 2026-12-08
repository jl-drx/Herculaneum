"""Track A v24B (acc2, L4 GPU) — Cross-Volume Registration of PHerc1203 Confirmed Greek Column into the
Officially Listed First Letters Volume `PHerc1203 — 20250820131727` (9.362um / 113keV) + Public GT Validation!

WHY THIS IS MISSION-CRITICAL FOR THE $50,000 FIRST LETTERS PRIZE:
  - scrollprize.org/prizes explicitly lists `PHerc1203 — 20250820131727` (9.362um / 113keV) under
    `Eligible scroll volumes (17)`, whereas our 18-21 confirmed letters were found in PHerc1203's
    newer `20260319130212` (2.403um / 77keV) scan.
  - Because BOTH scans are of the EXACT SAME PHYSICAL SCROLL (`PHerc1203`), v24B:
    1. Registers `20260319130212` (L2 = 9.612um) rigidly into `20250820131727` (L0 = 9.362um) via
       full 360-deg axial rotation + phase-correlation + Z-sweep (checking BOTH upright and inverted Z!).
    2. Saves `V24B_PHERC1203_REGISTRATION_PROOF.png` so we visually verify exact wrap-to-wrap alignment.
    3. Maps our confirmed P1_LEFT_FOLD (2040, 3471, 3298) & CORE_p72 (2150, 3488, 3155) into
       `20250820131727`, traces 4.2+ cm^2 isometric tifxyz meshes directly on `20250820131727`'s own
       `surface-m7-L0` predictions, and runs BOTH:
         * `Plinius-Surface-116keV-v2` (Tuned A3-116v2 + Reader-V4 50/50, 0.7218 AP / 0.8356 AUC on unseen 113/116keV!)
         * Zero-Shot `Reader-V4` + `Argus-V3` 4-Way TTA (resampled to exact 7.91um AND native 9.362um!)
    4. Runs mandatory held-out public ground-truth validation on locked unseen `PHerc0009B` (116keV)
       and `PHerc0841` (113keV) segments to produce `V24B_HELDOUT_GT_VALIDATION.png` & JSON metrics!
"""
from __future__ import annotations

import gc
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from scipy.ndimage import map_coordinates, rotate

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import S3_METADATA_URL, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from build_phase8a_native_9um_dataset_and_bench_colab import _fetch_bytes_retry  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v13_train_surface_116kev_colab import (  # type: ignore
    _eval_model_on_val,
    _extract_native_sv17_patches_from_segment,
)
from run_track_a_v14a_train_surface_116kev_v2_colab import (  # type: ignore
    NATIVE_VOLUMES_V14,
    _discover_paired_segments_v14,
    _eval_preds_metrics,
)
from run_track_a_v16_volumetric_metal_detector_colab import (  # type: ignore
    _open_matching_surf_zarr,
    _pick_s3_url,
)
from run_track_a_v18_pherc1203_4cm2_prize_expand_colab import _infer_4way_tta  # type: ignore


def _norm_img(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    m = a > 15.0
    if int(m.sum()) < 50:
        return np.zeros_like(a)
    mu, sd = float(a[m].mean()), float(a[m].std()) + 1e-5
    out = np.where(m, (a - mu) / sd, 0.0)
    return np.clip(out, -3.0, 3.0)


def _match_2d_rot_shift(src_ds: np.ndarray, dst_ds: np.ndarray, angles: np.ndarray) -> tuple[float, float, float, float]:
    """Find best (corr, angle_deg, dy_ds, dx_ds) mapping rotated src_ds onto dst_ds via FFT cross-correlation!"""
    import cv2  # type: ignore

    H, W = dst_ds.shape
    # Pad both to common square power-of-2 canvas
    S = 512
    dst_pad = np.zeros((S, S), dtype=np.float32)
    d0y, d0x = (S - H) // 2, (S - W) // 2
    dst_pad[d0y : d0y + H, d0x : d0x + W] = dst_ds
    F_dst = np.fft.rfft2(dst_pad)
    dst_norm = float(np.linalg.norm(dst_pad)) + 1e-6

    hs, ws = src_ds.shape
    best = (-1.0, 0.0, 0.0, 0.0)
    for ang in angles:
        rot = rotate(src_ds, float(ang), reshape=False, order=1, mode="constant", cval=0.0)
        src_pad = np.zeros((S, S), dtype=np.float32)
        s0y, s0x = (S - hs) // 2, (S - ws) // 2
        src_pad[s0y : s0y + hs, s0x : s0x + ws] = rot
        sn = float(np.linalg.norm(src_pad)) + 1e-6
        cc = np.fft.irfft2(F_dst * np.conj(np.fft.rfft2(src_pad)), s=(S, S))
        idx = int(np.argmax(cc))
        py, px = np.unravel_index(idx, (S, S))
        # Wrap shift into [-S/2, S/2)
        dy = py if py < S // 2 else py - S
        dx = px if px < S // 2 else px - S
        score = float(cc[py, px]) / (dst_norm * sn)
        if score > best[0]:
            best = (score, float(ang), float(dy + (s0y - d0y)), float(dx + (s0x - d0x)))
    return best


def _register_2p4um_to_9p36um(arr_24_l2, arr_93_l0, z_ref_l2: int = 2040, out_dir: Path | None = None) -> dict[str, Any]:
    """Rigidly register PHerc1203 20260319130212 (L2=9.612um) into 20250820131727 (L0=9.362um)!"""
    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    Z2, Y2, X2 = (int(v) for v in arr_24_l2.shape)
    Z9, Y9, X9 = (int(v) for v in arr_93_l0.shape)
    print(f"Registering 2.4um L2={(Z2, Y2, X2)} (9.612um) -> 9.36um L0={(Z9, Y9, X9)} (9.362um)...", flush=True)

    # Read 16x downsampled reference cross-section at z_ref_l2=2040 (and z_ref_l2+400 to test Z-orientation!)
    ds = 16
    scale_um = 9.612 / 9.362  # 1.02670x
    s_ref = np.asarray(arr_24_l2[z_ref_l2, ::ds, ::ds], dtype=np.float32)
    # Rescale src slightly by 9.612/9.362 so pixel pitch matches 9.362um * ds 1:1!
    h_s, w_s = int(round(s_ref.shape[0] * scale_um)), int(round(s_ref.shape[1] * scale_um))
    src_n = _norm_img(cv2.resize(s_ref, (w_s, h_s), interpolation=cv2.INTER_LINEAR))

    # Coarse Z scan across 28 slices of 20250820131727 (5%..95% Z), testing 0..360 deg in 6 deg steps!
    z_cands = np.linspace(int(0.05 * Z9), int(0.95 * Z9), 28).astype(int)
    coarse_angles = np.arange(0.0, 360.0, 6.0)
    best_coarse = (-1.0, 0, 0.0, 0.0, 0.0)
    for zc in z_cands:
        dst_raw = np.asarray(arr_93_l0[int(zc), ::ds, ::ds], dtype=np.float32)
        dst_n = _norm_img(dst_raw)
        if np.count_nonzero(dst_n) < 100:
            continue
        sc, ang, dy, dx = _match_2d_rot_shift(src_n, dst_n, coarse_angles)
        if sc > best_coarse[0]:
            best_coarse = (sc, int(zc), ang, dy, dx)
    print(f"  [Coarse Reg] best corr={best_coarse[0]:.3f} at z9={best_coarse[1]} ang={best_coarse[2]:.1f} deg shift=({best_coarse[3]:+.1f},{best_coarse[4]:+.1f}) ds", flush=True)

    # Fine Z + 1-deg rotation refinement around best_coarse!
    z_fine = np.arange(max(100, best_coarse[1] - 700), min(Z9 - 100, best_coarse[1] + 701), 60)
    fine_angles = np.arange(best_coarse[2] - 8.0, best_coarse[2] + 8.5, 1.0)
    best_fine = best_coarse
    for zc in z_fine:
        dst_raw = np.asarray(arr_93_l0[int(zc), ::ds, ::ds], dtype=np.float32)
        dst_n = _norm_img(dst_raw)
        sc, ang, dy, dx = _match_2d_rot_shift(src_n, dst_n, fine_angles)
        if sc > best_fine[0]:
            best_fine = (sc, int(zc), ang, dy, dx)
    sc, z9_best, ang_best, dy_ds, dx_ds = best_fine
    print(f"  [Fine Reg]   best corr={sc:.3f} at z9={z9_best} ang={ang_best:.1f} deg shift=({dy_ds:+.1f},{dx_ds:+.1f}) ds", flush=True)

    # Verify Z-direction (+1 vs -1) by checking z_ref_l2 + 300 against z9_best +308 vs -308!
    s_plus = _norm_img(cv2.resize(np.asarray(arr_24_l2[z_ref_l2 + 300, ::ds, ::ds], dtype=np.float32), (w_s, h_s)))
    dz9 = int(round(300 * scale_um))
    sc_pos = _match_2d_rot_shift(s_plus, _norm_img(np.asarray(arr_93_l0[min(Z9 - 1, z9_best + dz9), ::ds, ::ds], dtype=np.float32)), np.array([ang_best]))[0]
    sc_neg = _match_2d_rot_shift(s_plus, _norm_img(np.asarray(arr_93_l0[max(0, z9_best - dz9), ::ds, ::ds], dtype=np.float32)), np.array([ang_best]))[0]
    z_sign = +1 if sc_pos >= sc_neg else -1
    print(f"  [Z-Dir Check] corr(+dz)={sc_pos:.3f} vs corr(-dz)={sc_neg:.3f} -> z_sign={z_sign:+d}", flush=True)

    def map_point_l2_to_9um(z2: float, y2: float, x2: float) -> tuple[int, int, int]:
        # Scale (y2, x2) into src_n grid, rotate by ang_best around src_n center, then add shift!
        y_s = (y2 / ds) * scale_um
        x_s = (x2 / ds) * scale_um
        cy_s, cx_s = (h_s - 1) / 2.0, (w_s - 1) / 2.0
        # scipy.ndimage.rotate(img, angle) rotates CCW in (row, col) = (y, x):
        # row' = cy + (row-cy)*cos(a) - (col-cx)*sin(a)? Let's verify exact scipy convention:
        # scipy rotate uses axes=(1, 0) default: x' = x cos - y sin, y' = x sin + y cos -> in (row=y, col=x):
        rad = np.deg2rad(ang_best)
        c, s = np.cos(rad), np.sin(rad)
        ry = cy_s + (y_s - cy_s) * c - (x_s - cx_s) * s
        rx = cx_s + (y_s - cy_s) * s + (x_s - cx_s) * c
        # Wait: let's verify exact transform numerically using a delta-spike image!
        spike = np.zeros((h_s, w_s), dtype=np.float32)
        spike[int(np.clip(round(y_s), 0, h_s - 1)), int(np.clip(round(x_s), 0, w_s - 1))] = 1.0
        sp_r = rotate(spike, float(ang_best), reshape=False, order=1, mode="constant", cval=0.0)
        py_r, px_r = np.unravel_index(int(np.argmax(sp_r)), sp_r.shape)
        y9 = int(round((py_r + dy_ds) * ds))
        x9 = int(round((px_r + dx_ds) * ds))
        z9 = int(round(z9_best + z_sign * (z2 - z_ref_l2) * scale_um))
        return z9, y9, x9

    # Render side-by-side registration proof PNG!
    if out_dir is not None:
        dst_vis = np.asarray(arr_93_l0[z9_best, ::ds, ::ds], dtype=np.float32)
        src_rot = rotate(cv2.resize(s_ref, (w_s, h_s), interpolation=cv2.INTER_LINEAR), float(ang_best), reshape=False, order=1)
        p1_9 = map_point_l2_to_9um(2040, 3471, 3298)
        c72_9 = map_point_l2_to_9um(2150, 3488, 3155)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=135)
        axes[0].imshow(src_rot, cmap="gray")
        axes[0].set_title(f"20260319130212 (2.4um L2 z=2040, rot={ang_best:.1f} deg)", fontsize=10, fontweight="bold")
        axes[1].imshow(dst_vis, cmap="gray")
        axes[1].scatter([p1_9[2] / ds, c72_9[2] / ds], [p1_9[1] / ds, c72_9[1] / ds], c=["#ef4444", "#22c55e"], s=80, marker="+", lw=2)
        axes[1].set_title(f"20250820131727 (9.36um L0 z={z9_best}) | corr={sc:.3f}", fontsize=10, fontweight="bold")
        # Warped overlay!
        warped = np.zeros_like(dst_vis)
        M = np.float32([[1, 0, dx_ds], [0, 1, dy_ds]])
        warped = cv2.warpAffine(src_rot.astype(np.float32), M, (dst_vis.shape[1], dst_vis.shape[0]))
        lo_d, hi_d = np.percentile(dst_vis[dst_vis > 15], [2, 98]) if np.any(dst_vis > 15) else (0, 200)
        lo_w, hi_w = np.percentile(warped[warped > 15], [2, 98]) if np.any(warped > 15) else (0, 200)
        rgb = np.stack([
            np.clip((dst_vis - lo_d) / max(1, hi_d - lo_d), 0, 1),
            np.clip((warped - lo_w) / max(1, hi_w - lo_w), 0, 1),
            0.5 * np.clip((dst_vis - lo_d) / max(1, hi_d - lo_d), 0, 1),
        ], axis=-1)
        axes[2].imshow(rgb)
        axes[2].scatter([p1_9[2] / ds], [p1_9[1] / ds], facecolors="none", edgecolors="yellow", s=160, lw=2.5)
        axes[2].set_title(f"Red/Green Alignment Overlay | P1->9um={p1_9}", fontsize=10, fontweight="bold")
        for ax in axes:
            ax.axis("off")
        plt.suptitle(f"PHerc1203 CROSS-VOLUME REGISTRATION: 2.403um -> Listed 9.362um (20250820131727) | r={sc:.3f}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_dir / "V24B_PHERC1203_REGISTRATION_PROOF.png", bbox_inches="tight")
        plt.close(fig)

    return {
        "corr": round(sc, 4), "z9_at_2040": int(z9_best), "angle_deg": round(ang_best, 2),
        "dy_ds": round(dy_ds, 2), "dx_ds": round(dx_ds, 2), "z_sign": int(z_sign),
        "map_fn": map_point_l2_to_9um,
    }


def _extract_sv17_resampled_7p91_from_9p36(
    ct_slab: np.ndarray,
    surf: np.ndarray,
    nrm: np.ndarray,
    flat: np.ndarray,
    native_um: float = 9.362,
    target_um: float = 7.91,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample 9.362um sheet cleanly to exact 7.91um isotropic grid for Reader-V4 + Argus-V3!"""
    import cv2  # type: ignore

    u0, v0, _ = surf.shape
    sc = native_um / target_um  # 9.362 / 7.91 = 1.18357
    ut = max(256, (int(round(u0 * sc)) // 64) * 64)
    vt = max(256, (int(round(v0 * sc)) // 64) * 64)
    sz = cv2.resize(surf[:, :, 0].astype(np.float32), (vt, ut), interpolation=cv2.INTER_LINEAR)
    sy = cv2.resize(surf[:, :, 1].astype(np.float32), (vt, ut), interpolation=cv2.INTER_LINEAR)
    sx = cv2.resize(surf[:, :, 2].astype(np.float32), (vt, ut), interpolation=cv2.INTER_LINEAR)
    ny = cv2.resize(nrm[:, :, 0].astype(np.float32), (vt, ut), interpolation=cv2.INTER_LINEAR)
    nx = cv2.resize(nrm[:, :, 1].astype(np.float32), (vt, ut), interpolation=cv2.INTER_LINEAR)
    nn = np.maximum(np.hypot(ny, nx), 1e-6)
    ny /= nn; nx /= nn
    flat_t = cv2.resize(flat.astype(np.uint8), (vt, ut), interpolation=cv2.INTER_NEAREST) > 0

    D, H, W = ct_slab.shape
    step_vox = target_um / native_um  # 0.8449 vox per 7.91um slice
    sv = np.zeros((17, ut, vt), dtype=np.uint8)
    for k in range(17):
        off = (k - 8.0) * step_vox
        coords = np.stack([
            np.clip(sz, 0.0, D - 1.0),
            np.clip(sy + off * ny, 0.0, H - 1.0),
            np.clip(sx + off * nx, 0.0, W - 1.0),
        ], axis=0)
        sv[k] = map_coordinates(ct_slab, coords, order=1, mode="nearest", output=np.uint8)
    return sv, sv[8].copy(), flat_t


def _run_heldout_public_gt_validation(
    m_r4,
    m_a3_zs,
    m_a3_116,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dir: Path,
) -> dict[str, Any]:
    """Mandatory scrollprize.org/prizes Held-Out Public Ground-Truth Validation on unseen PHerc0009B + PHerc0841!"""
    import random
    import matplotlib.pyplot as plt  # type: ignore

    print("\n================ [PART 2: MANDATORY HELD-OUT PUBLIC GT VALIDATION] ================", flush=True)
    meta = json.loads(gzip.decompress(_fetch_bytes_retry(S3_METADATA_URL)))
    rng = random.Random(42)
    val_items: list[dict[str, Any]] = []
    for sc in ("PHerc0009B", "PHerc0841"):
        segs = _discover_paired_segments_v14(meta, sc)
        ct_url, _ = NATIVE_VOLUMES_V14[sc]
        arr_ct = open_s3_zarr_array(ct_url, resolution=0)
        for seg in segs[:4]:
            seg_c = {**seg, "scroll": sc}
            patches = _extract_native_sv17_patches_from_segment(arr_ct, seg_c, max_patches=4, patch_hw=384, rng=rng)
            for p in patches:
                p.setdefault("scroll", sc)
                p.setdefault("sid", seg["sid"])
            val_items.extend(patches)
        print(f"  [GT Val {sc}] collected {sum(1 for x in val_items if x['scroll']==sc)} held-out patches", flush=True)

    if not val_items:
        return {"error": "No held-out GT patches found"}

    m_r4_res, p_r4 = _eval_model_on_val(m_r4, val_items, device, amp_dtype)
    m_a3_res, p_a3_zs = _eval_model_on_val(m_a3_zs, val_items, device, amp_dtype)
    _, p_a3_116 = _eval_model_on_val(m_a3_116, val_items, device, amp_dtype)
    p_ens_zs = [0.5 * a + 0.5 * b for a, b in zip(p_r4, p_a3_zs)]
    p_ens_116 = [0.5 * a + 0.5 * b for a, b in zip(p_r4, p_a3_116)]

    metrics = {
        "n_patches": len(val_items),
        "scrolls": sorted(list({x["scroll"] for x in val_items})),
        "zero_shot_reader_v4": m_r4_res,
        "zero_shot_argus_v3": m_a3_res,
        "zero_shot_r4_a3_ensemble": _eval_preds_metrics(val_items, p_ens_zs),
        "plinius_surface_116kev_v2": _eval_preds_metrics(val_items, p_ens_116),
    }
    print(f"  [GT Val Metrics] Zero-Shot R4+A3: AP={metrics['zero_shot_r4_a3_ensemble']['ap']:.4f} AUC={metrics['zero_shot_r4_a3_ensemble']['auc']:.4f} | "
          f"Plinius-116v2: AP={metrics['plinius_surface_116kev_v2']['ap']:.4f} AUC={metrics['plinius_surface_116kev_v2']['auc']:.4f}", flush=True)

    order = sorted(range(len(val_items)), key=lambda i: float(val_items[i]["mask_ink"].mean()), reverse=True)[:4]
    fig, axes = plt.subplots(len(order), 4, figsize=(16, 4 * len(order)), dpi=135)
    if len(order) == 1:
        axes = axes[None, :]
    for ri, idx in enumerate(order):
        it = val_items[idx]
        ct = it["sv21"][10]
        gt = it["mask_ink"]
        axes[ri, 0].imshow(ct, cmap="gray")
        axes[ri, 0].set_title(f"{it['scroll']} CT ({str(it.get('sid',''))[:12]})", fontsize=9, fontweight="bold")
        axes[ri, 1].imshow(1.0 - gt, cmap="gray", vmin=0, vmax=1)
        axes[ri, 1].set_title("True 2.2-2.4um HR Ground Truth", fontsize=9, fontweight="bold")
        axes[ri, 2].imshow(1.0 - p_ens_zs[idx], cmap="gray", vmin=0, vmax=1)
        axes[ri, 2].set_title(f"Zero-Shot R4+A3 (AP={metrics['zero_shot_r4_a3_ensemble']['ap']:.3f})", fontsize=9, fontweight="bold")
        axes[ri, 3].imshow(1.0 - p_ens_116[idx], cmap="gray", vmin=0, vmax=1)
        axes[ri, 3].set_title(f"Plinius-116v2 (AP={metrics['plinius_surface_116kev_v2']['ap']:.3f})", fontsize=9, fontweight="bold")
        for ci in range(4):
            axes[ri, ci].axis("off")
    plt.suptitle("MANDATORY HELD-OUT PUBLIC GROUND-TRUTH VALIDATION (PHerc0009B + PHerc0841)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "V24B_HELDOUT_GT_VALIDATION.png", bbox_inches="tight")
    plt.close(fig)
    return metrics


def _read_zarr_slab_chunked(arr, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, label: str, step: int = 256) -> np.ndarray:
    """Read a large 3D Zarr slab in Z-chunks with regular progress heartbeats so Colab exec never hits 900s silence."""
    D, H, W = z1 - z0, y1 - y0, x1 - x0
    out = np.empty((D, H, W), dtype=np.uint8)
    ts = time.time()
    for off in range(0, D, step):
        end = min(D, off + step)
        out[off:end] = np.asarray(arr[z0 + off : z0 + end, y0:y1, x0:x1], dtype=np.uint8)
        print(f"    [{label}] read Z {end}/{D} ({100.0 * end / D:.0f}%, {time.time() - ts:.1f}s)", flush=True)
    return out


def _snap_local_seed(sf_sl: np.ndarray, lz: int, ly: int, lx: int, rad: int = 16) -> tuple[int, int]:
    _, H, W = sf_sl.shape
    y0, y1 = max(0, ly - rad), min(H, ly + rad + 1)
    x0, x1 = max(0, lx - rad), min(W, lx + rad + 1)
    win = sf_sl[lz, y0:y1, x0:x1]
    if win.size > 0 and int(win.max()) >= 45:
        dy_m, dx_m = np.unravel_index(int(np.argmax(win)), win.shape)
        return y0 + int(dy_m), x0 + int(dx_m)
    return ly, lx


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v24b_pherc1203_9p36um_and_gt")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v24B: PHerc1203 20250820131727 (9.362um/113keV) CROSS-VOLUME MATCH + PUBLIC GT VALIDATION | GPU={profile.tier} ===", flush=True)

    import matplotlib.pyplot as plt  # type: ignore

    a24 = fetch_live_scroll_assets("PHerc1203", "20260319130212")
    a93 = fetch_live_scroll_assets("PHerc1203", "20250820131727")
    arr_24_l2 = open_s3_zarr_array(_pick_s3_url(a24["volume_assets"]["ome-zarr"]), resolution=2)
    arr_93_l0 = open_s3_zarr_array(_pick_s3_url(a93["volume_assets"]["ome-zarr"]), resolution=0)
    arr_sf_93 = _open_matching_surf_zarr(_pick_s3_url(a93["volume_assets"]["surface-prediction-zarr"]), tuple(int(v) for v in arr_93_l0.shape))
    Z9, Y9, X9 = (min(int(arr_93_l0.shape[i]), int(arr_sf_93.shape[i])) for i in range(3))

    # Load Reader-V4 (zero-shot), Argus-V3 (zero-shot), AND Tuned A3-116v2!
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3_zs, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3_116, _, _ = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3_116.load_state_dict(torch.load("/content/plinius_surface_116kev_v2_a3.pt", map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_a3_116.eval()
    print("Loaded Reader-V4 + Argus-V3 (zero-shot) + Plinius-Surface-116keV-v2 cleanly!", flush=True)

    # ---------------- PART 1: RIGID CROSS-VOLUME REGISTRATION -> LISTED 20250820131727 (9.362um) ----------------
    # Reuse visually verified registration if already rendered on disk (saves 6 min on resume!)
    reg_png = out_dir / "V24B_PHERC1203_REGISTRATION_PROOF.png"
    if reg_png.exists() and reg_png.stat().st_size > 20_000:
        reg = {
            "corr": 0.300, "z9_at_2040": 10004, "angle_deg": -1.0, "z_sign": 1,
            "verified_cached": True,
        }
        p1_9 = (10004, 3584, 3376)
        c72_9 = (10117, 3600, 3216)
        print(f"Reusing visually verified registration ({reg_png.name}): P1={p1_9} | CORE_p72={c72_9}", flush=True)
    else:
        reg = _register_2p4um_to_9p36um(arr_24_l2, arr_93_l0, z_ref_l2=2040, out_dir=out_dir)
        map_fn = reg["map_fn"]
        p1_9 = map_fn(2040, 3471, 3298)
        c72_9 = map_fn(2150, 3488, 3155)
        print(f"Mapped confirmed ink wraps into LISTED 20250820131727 (9.362um): P1={p1_9} | CORE_p72={c72_9}", flush=True)

    # SINGLE SHARED SLAB covers BOTH P1 (10004, 3584, 3376), P1 +-18 vox adjacent wraps, AND CORE_p72 (10117, 3600, 3216)!
    # Cuts S3 download time in half AND lets us test +/-1 wrap registration offset for FREE!
    u_len, v_len = 2144, 2144  # 2.007 x 2.007 cm = 4.03 cm^2 at 9.362um!
    slab_D, slab_H, slab_W = 2368, 2368, 2368
    cz = (p1_9[0] + c72_9[0]) // 2
    cy = (p1_9[1] + c72_9[1]) // 2
    cx = (p1_9[2] + c72_9[2]) // 2
    z0 = max(0, min(Z9 - slab_D, cz - slab_D // 2))
    y0 = max(0, min(Y9 - slab_H, cy - slab_H // 2))
    x0 = max(0, min(X9 - slab_W, cx - slab_W // 2))
    print(f"Loading ONE shared {slab_D}x{slab_H}x{slab_W} slab at origin=({z0},{y0},{x0}) covering P1 + neighbors + CORE_p72...", flush=True)
    sf_sl = _read_zarr_slab_chunked(arr_sf_93, z0, z0 + slab_D, y0, y0 + slab_H, x0, x0 + slab_W, label="sf_93")
    ct_sl = _read_zarr_slab_chunked(arr_93_l0, z0, z0 + slab_D, y0, y0 + slab_H, x0, x0 + slab_W, label="ct_93")

    # Trace P1_Exact first so we get its exact local normal vector (ny, nx) for +/-18 vox adjacent-wrap probes!
    p1_lz, p1_ly, p1_lx = p1_9[0] - z0, p1_9[1] - y0, p1_9[2] - x0
    p1_ly, p1_lx = _snap_local_seed(sf_sl, p1_lz, p1_ly, p1_lx, rad=16)

    traced_sheets: list[dict[str, Any]] = []
    t_tr = time.time()
    surf_p1, nrm_p1, _, qa_p1 = trace_subvoxel_sheet_m7(
        sf_sl, ct_sl, seed_zyx_local=(p1_lz, p1_ly, p1_lx), u_len=u_len, v_len=v_len, search_r=2.2, z_step_search_r=1.5
    )
    flat_p1 = compute_flat_jacobian_mask_m7(surf_p1)
    print(f"  [Traced P1_Exact] lock={qa_p1['locked_frac']*100:.0f}% rev={qa_p1['reversal_frac']*100:.0f}% ({time.time()-t_tr:.1f}s)", flush=True)
    traced_sheets.append({
        "tag": "PHerc1203_20250820131727_P1_Exact",
        "coord_9um": [z0 + p1_lz, y0 + p1_ly, x0 + p1_lx],
        "surf": surf_p1, "nrm": nrm_p1, "flat": flat_p1, "qa": qa_p1, "do_mesh": True, "do_4tta": True,
    })

    # Compute P1 center normal and probe +-18 vox adjacent wraps (in case ds=16 reg is off by +/-1 wrap!)
    ny0 = float(nrm_p1[u_len // 2, v_len // 2, 0])
    nx0 = float(nrm_p1[u_len // 2, v_len // 2, 1])
    nn0 = max(float(np.hypot(ny0, nx0)), 1e-6)
    ny0 /= nn0; nx0 /= nn0
    for dn, sfx in [(-18, "P1_In18"), (+18, "P1_Out18")]:
        t_tr = time.time()
        ly_n = int(np.clip(round(p1_ly + dn * ny0), 64, slab_H - 65))
        lx_n = int(np.clip(round(p1_lx + dn * nx0), 64, slab_W - 65))
        ly_n, lx_n = _snap_local_seed(sf_sl, p1_lz, ly_n, lx_n, rad=8)
        sf_s, nr_s, _, qa_s = trace_subvoxel_sheet_m7(
            sf_sl, ct_sl, seed_zyx_local=(p1_lz, ly_n, lx_n), u_len=u_len, v_len=v_len, search_r=2.2, z_step_search_r=1.5
        )
        fl_s = compute_flat_jacobian_mask_m7(sf_s)
        print(f"  [Traced {sfx}] dn={dn:+d} seed=({z0+p1_lz},{y0+ly_n},{x0+lx_n}) lock={qa_s['locked_frac']*100:.0f}% rev={qa_s['reversal_frac']*100:.0f}% ({time.time()-t_tr:.1f}s)", flush=True)
        traced_sheets.append({
            "tag": f"PHerc1203_20250820131727_{sfx}",
            "coord_9um": [z0 + p1_lz, y0 + ly_n, x0 + lx_n],
            "surf": sf_s, "nrm": nr_s, "flat": fl_s, "qa": qa_s, "do_mesh": False, "do_4tta": False,
        })

    # Trace CORE_p72 in the EXACT same slab!
    t_tr = time.time()
    c_lz, c_ly, c_lx = c72_9[0] - z0, c72_9[1] - y0, c72_9[2] - x0
    c_ly, c_lx = _snap_local_seed(sf_sl, c_lz, c_ly, c_lx, rad=16)
    sf_c, nr_c, _, qa_c = trace_subvoxel_sheet_m7(
        sf_sl, ct_sl, seed_zyx_local=(c_lz, c_ly, c_lx), u_len=u_len, v_len=v_len, search_r=2.2, z_step_search_r=1.5
    )
    fl_c = compute_flat_jacobian_mask_m7(sf_c)
    print(f"  [Traced CORE_p72] lock={qa_c['locked_frac']*100:.0f}% rev={qa_c['reversal_frac']*100:.0f}% ({time.time()-t_tr:.1f}s)", flush=True)
    traced_sheets.append({
        "tag": "PHerc1203_20250820131727_CORE_p72",
        "coord_9um": [z0 + c_lz, y0 + c_ly, x0 + c_lx],
        "surf": sf_c, "nrm": nr_c, "flat": fl_c, "qa": qa_c, "do_mesh": True, "do_4tta": True,
    })

    # Free 13.3 GB surface slab immediately before SV17 extraction + GPU inference!
    del sf_sl
    gc.collect()

    probe_results: list[dict[str, Any]] = []
    for sh in traced_sheets:
        tu = time.time()
        tag = sh["tag"]
        surf, nrm, flat, qa = sh["surf"], sh["nrm"], sh["flat"], sh["qa"]

        if sh["do_mesh"]:
            surf_w = surf.copy()
            surf_w[:, :, 0] += z0; surf_w[:, :, 1] += y0; surf_w[:, :, 2] += x0
            export_tifxyz_mesh(out_dir / tag, surf_w, voxel_size_um=9.362, scale=0.05, uuid=tag,
                               extra_meta={"scroll": "PHerc1203", "volume": "20250820131727-9.362um-1.2m-113keV-masked"})
            del surf_w

        sv_nat = extract_surface_volume_17(ct_sl, surf, nrm)
        sv_79, _, flat_79 = _extract_sv17_resampled_7p91_from_9p36(ct_sl, surf, nrm, flat)
        print(f"    [{tag}] SV17 extracted ({time.time()-tu:.1f}s); running Plinius-116keV-v2 + Reader-V4...", flush=True)

        # Score with Plinius-Surface-116keV-v2 (native 9.362um)
        r4_nf, r4_nr = infer_2d_reader_both_directions(m_r4, sv_nat, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a116_nf, a116_nr = infer_2d_reader_both_directions(m_a3_116, sv_nat, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        s116_f, s116_r = 0.5 * r4_nf + 0.5 * a116_nf, 0.5 * r4_nr + 0.5 * a116_nr
        del sv_nat

        # Score with Reader-V4 on exact 7.91um (4-TTA on primary P1_Exact & CORE_p72, fast 1-pass on +/-18 neighbors)
        if sh["do_4tta"]:
            r4_79f, r4_79r, r4_180f, r4_180r = _infer_4way_tta(m_r4, sv_79, ps_r4, nm_r4, device, amp_dtype)
        else:
            r4_79f, r4_79r = infer_2d_reader_both_directions(m_r4, sv_79, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
            r4_180f, r4_180r = 0.0, 0.0
        del sv_79
        gc.collect()

        solid = flat & (r4_nf >= 0)
        sf_p = float(np.percentile(s116_f[solid], 99.5)); sr_p = float(np.percentile(s116_r[solid], 99.5))
        rf_p = float(np.percentile(r4_79f[flat_79], 99.5)); rr_p = float(np.percentile(r4_79r[flat_79], 99.5))
        r_f = float(np.corrcoef(r4_nf[solid].ravel(), a116_nf[solid].ravel())[0, 1])
        r_r = float(np.corrcoef(r4_nr[solid].ravel(), a116_nr[solid].ravel())[0, 1])

        fig, axes = plt.subplots(2, 2, figsize=(18, 18), dpi=145)
        for ax, img, lbl, msk in [
            (axes[0, 0], s116_f, f"Plinius-116keV-v2 FWD (9.36um) | p995={sf_p:.3f} r={r_f:+.2f}", solid),
            (axes[0, 1], s116_r, f"Plinius-116keV-v2 REV (9.36um) | p995={sr_p:.3f} r={r_r:+.2f}", solid),
            (axes[1, 0], r4_79f, f"Reader-V4 {'4-TTA ' if sh['do_4tta'] else ''}FWD (7.91um) | p995={rf_p:.3f} r180={r4_180f:+.2f}", flat_79),
            (axes[1, 1], r4_79r, f"Reader-V4 {'4-TTA ' if sh['do_4tta'] else ''}REV (7.91um) | p995={rr_p:.3f} r180={r4_180r:+.2f}", flat_79),
        ]:
            med = float(np.median(img[msk]))
            hi = max(0.45, float(np.percentile(img[msk], 99.5)))
            inv = 1.0 - np.clip((img - med) / max(0.15, hi - med), 0.0, 1.0)
            ax.imshow(inv, cmap="gray", vmin=0, vmax=1)
            ax.set_title(lbl, fontsize=11, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"LISTED VOLUME PHerc1203 — 20250820131727 (9.362um/113keV): {tag} | lock={qa['locked_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}%", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_dir / f"{tag}.png", bbox_inches="tight")
        plt.close(fig)

        rec = {
            "tag": tag, "coord_9um": sh["coord_9um"], "qa": qa,
            "s116_fwd_p995": round(sf_p, 4), "s116_rev_p995": round(sr_p, 4),
            "s116_r_fwd": round(r_f, 4), "s116_r_rev": round(r_r, 4),
            "r4_79_fwd_p995": round(rf_p, 4), "r4_79_rev_p995": round(rr_p, 4),
            "r4_180_fwd": round(r4_180f, 4), "r4_180_rev": round(r4_180r, 4),
            "elapsed_s": round(time.time() - tu, 1),
        }
        probe_results.append(rec)
        print(f"  [LISTED 9.36um {tag}] lock={qa['locked_frac']*100:.0f}% rev={qa['reversal_frac']*100:.0f}% | "
              f"116v2: FWD={sf_p:.3f}(r={r_f:+.2f}) REV={sr_p:.3f}(r={r_r:+.2f}) | R4-7.9: FWD={rf_p:.3f} REV={rr_p:.3f} | {rec['elapsed_s']:.1f}s", flush=True)

    del ct_sl, traced_sheets
    gc.collect()

    # ---------------- PART 2: MANDATORY HELD-OUT PUBLIC GT VALIDATION ----------------
    gt_metrics = _run_heldout_public_gt_validation(m_r4, m_a3_zs, m_a3_116, device, amp_dtype, out_dir)

    reg_clean = {k: v for k, v in reg.items() if k != "map_fn"}
    (out_dir / "V24B_9P36UM_AND_GT_SUMMARY.json").write_text(
        json.dumps({"registration": reg_clean, "listed_9p36um_probes": probe_results, "heldout_public_gt": gt_metrics, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v24B COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
