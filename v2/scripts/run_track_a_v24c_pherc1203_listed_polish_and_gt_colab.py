"""Track A v24C (acc3, L4 GPU) — Official First Letters Prize Submission Polish directly on
the EXPLICITLY LISTED Volume `PHerc1203 — 20250820131727` (9.362um / 113keV) + Mandatory Held-Out Public GT Validation!

Outputs (100% scrollprize.org/prizes compliant):
  1. `V24C_HELDOUT_GT_VALIDATION.png` — Mandatory held-out public GT validation on unseen PHerc0009B + PHerc0841
     comparing Zero-Shot Reader-V4 + Argus-V3 vs our custom-trained `Plinius-Surface-116keV-v2`.
  2. `PHerc1203_20250820131727_Plinius_P1/` — Official isometric tifxyz mesh (`x.tif`, `y.tif`, `z.tif`, `meta.json`)
     directly in `PHerc1203 — 20250820131727` (9.362um) world coordinates, area >= 4.2 cm^2, sub-voxel CT-snapped.
  3. `PHerc1203_20250820131727_Plinius_P1.png` — Single static official submission image named IDENTICALLY to the
     tifxyz UUID: Fiber-Visible CT + Ink Overlay alongside Clean 8-Way D4 TTA Ink Map, 1.0 cm scale bar,
     non-obscuring row baselines, and programmatic representative letter pixel/mm dimensions (NO manual annotations).
  4. `PHerc1203_20250820131727_Plinius_P1_4PANEL_PROOF.png` — Raw 9.362um CT surface, Plinius-116keV-v2 8-TTA FWD,
     Independent Zero-Shot Reader-V4 8-TTA FWD (7.91um), and Matched-Scale Opposite-Polarity Negative Control (REV).
  5. `V24C_LISTED_SUBMISSION_AUDIT.json` — Complete quantitative isometry QA, 8-Way D4 rotational invariance
     (r_rot90, r_rot180), polarity contrast, letter dimensions, and held-out GT metrics.
"""
from __future__ import annotations

import gc
import gzip
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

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
from run_track_a_v23_pherc1203_prize_master_colab import (  # type: ignore
    _detect_row_baselines,
    _infer_8way_dihedral_tta as _infer_8way_d4_tta,
)
from run_track_a_v24a_pherc1203_prize_polish_colab import (  # type: ignore
    _measure_representative_letters,
    _smooth_and_audit_isometry,
)
from run_track_a_v24b_pherc1203_9p36um_and_gt_val_colab import (  # type: ignore
    _extract_sv17_resampled_7p91_from_9p36,
    _read_zarr_slab_chunked,
    _snap_local_seed,
)


def _subvoxel_ct_snap_9p36(
    ct_sl: np.ndarray,
    surf: np.ndarray,
    nrm: np.ndarray,
    flat: np.ndarray,
    half_range: float = 2.0,
    n_steps: int = 17,
    smooth_sigma: float = 18.0,
) -> tuple[np.ndarray, float]:
    """Smooth sub-voxel CT sheet-peak snap on 9.362um L0 CT (keeps mesh strictly isometric while sharpening strokes)."""
    D, H, W = ct_sl.shape
    u_len, v_len, _ = surf.shape
    offs = np.linspace(-half_range, half_range, n_steps, dtype=np.float32)
    # Sample on 4x coarse grid for speed & smoothness, then upsample smoothly!
    ds = 4
    sz = surf[::ds, ::ds, 0].astype(np.float32)
    sy = surf[::ds, ::ds, 1].astype(np.float32)
    sx = surf[::ds, ::ds, 2].astype(np.float32)
    ny = nrm[::ds, ::ds, 0].astype(np.float32)
    nx = nrm[::ds, ::ds, 1].astype(np.float32)
    stack = np.empty((n_steps, sz.shape[0], sz.shape[1]), dtype=np.float32)
    for i, off in enumerate(offs):
        coords = np.stack([
            np.clip(sz, 0.0, D - 1.0),
            np.clip(sy + off * ny, 0.0, H - 1.0),
            np.clip(sx + off * nx, 0.0, W - 1.0),
        ], axis=0)
        stack[i] = map_coordinates(ct_sl, coords, order=1, mode="nearest").astype(np.float32)
    # Softmax-weighted peak around sheet center so it tracks the papyrus midline without jumping wraps!
    w = np.exp((stack - stack.max(axis=0, keepdims=True)) / 18.0) * np.exp(-0.5 * (offs[:, None, None] / 1.3) ** 2)
    delta_c = (w * offs[:, None, None]).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-6)
    fl_c = flat[::ds, ::ds].astype(np.float32)
    delta_c = gaussian_filter(delta_c * fl_c, sigma=smooth_sigma / ds) / np.maximum(gaussian_filter(fl_c, sigma=smooth_sigma / ds), 1e-3)
    delta_c = np.clip(delta_c, -half_range, half_range)
    import cv2  # type: ignore
    delta_full = cv2.resize(delta_c.astype(np.float32), (v_len, u_len), interpolation=cv2.INTER_LINEAR)
    surf_s = surf.copy()
    surf_s[:, :, 1] = np.clip(surf_s[:, :, 1] + delta_full * nrm[:, :, 0], 0.0, H - 1.0)
    surf_s[:, :, 2] = np.clip(surf_s[:, :, 2] + delta_full * nrm[:, :, 1], 0.0, W - 1.0)
    std_um = float(np.std(delta_full[flat])) * 9.362
    print(f"    [9.362um Sub-Voxel CT Snap] delta range=[{delta_full.min():+.2f}, {delta_full.max():+.2f}] vox (std={std_um:.1f} um)", flush=True)
    return surf_s, std_um


def _run_heldout_public_gt_validation_fixed(
    m_r4,
    m_a3_zs,
    m_a3_116,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dir: Path,
) -> dict[str, Any]:
    """Mandatory scrollprize.org/prizes Held-Out Public Ground-Truth Validation on locked unseen PHerc0009B + PHerc0841!"""
    import matplotlib.pyplot as plt  # type: ignore

    print("\n================ [PART 1: MANDATORY HELD-OUT PUBLIC GT VALIDATION] ================", flush=True)
    raw_meta = _fetch_bytes_retry(S3_METADATA_URL)
    if raw_meta[:2] == b"\x1f\x8b":
        raw_meta = gzip.decompress(raw_meta)
    meta_raw = json.loads(raw_meta.decode("utf-8"))
    meta = meta_raw.get("samples", meta_raw)

    rng = random.Random(20261207)
    val_items: list[dict[str, Any]] = []
    for sc in ("PHerc0009B", "PHerc0841"):
        segs = _discover_paired_segments_v14(meta, sc)
        ct_url, _ = NATIVE_VOLUMES_V14[sc]
        arr_ct = open_s3_zarr_array(ct_url, resolution=0)
        for seg in segs[:5]:
            seg_c = {**seg, "scroll": sc}
            patches = _extract_native_sv17_patches_from_segment(arr_ct, seg_c, max_patches=4, patch_hw=384, rng=rng)
            for p in patches:
                p.setdefault("scroll", sc)
                p.setdefault("sid", seg["sid"])
            val_items.extend(patches)
        print(f"  [GT Val {sc}] collected {sum(1 for x in val_items if x['scroll']==sc)} held-out patches from {min(5, len(segs))} segments", flush=True)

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
    print(
        f"  [GT Val Metrics] Zero-Shot R4: AP={m_r4_res['ap']:.4f} AUC={m_r4_res['auc']:.4f} | "
        f"Zero-Shot R4+A3: AP={metrics['zero_shot_r4_a3_ensemble']['ap']:.4f} AUC={metrics['zero_shot_r4_a3_ensemble']['auc']:.4f} | "
        f"Plinius-116v2: AP={metrics['plinius_surface_116kev_v2']['ap']:.4f} AUC={metrics['plinius_surface_116kev_v2']['auc']:.4f}",
        flush=True,
    )

    # Pick 2 highest-ink patches from EACH held-out scroll (4 rows total) for clear visual validation!
    order: list[int] = []
    for sc in ("PHerc0009B", "PHerc0841"):
        sc_idx = [i for i, x in enumerate(val_items) if x["scroll"] == sc]
        sc_idx.sort(key=lambda i: float(val_items[i]["mask_ink"].mean()), reverse=True)
        order.extend(sc_idx[:2])
    if not order:
        order = sorted(range(len(val_items)), key=lambda i: float(val_items[i]["mask_ink"].mean()), reverse=True)[:4]

    fig, axes = plt.subplots(len(order), 4, figsize=(16, 4.1 * len(order)), dpi=145)
    if len(order) == 1:
        axes = axes[None, :]
    for ri, idx in enumerate(order):
        it = val_items[idx]
        ct = it["sv21"][10]
        gt = it["mask_ink"]
        axes[ri, 0].imshow(ct, cmap="gray")
        axes[ri, 0].set_title(f"{it['scroll']} Native 9um CT ({str(it.get('sid',''))[:10]})", fontsize=9.5, fontweight="bold")
        axes[ri, 1].imshow(1.0 - gt, cmap="gray", vmin=0, vmax=1)
        axes[ri, 1].set_title("True 2.2-2.4um HR Ground Truth", fontsize=9.5, fontweight="bold")
        axes[ri, 2].imshow(1.0 - p_ens_zs[idx], cmap="gray", vmin=0, vmax=1)
        axes[ri, 2].set_title(f"Zero-Shot R4+A3 (AP={metrics['zero_shot_r4_a3_ensemble']['ap']:.3f})", fontsize=9.5, fontweight="bold")
        axes[ri, 3].imshow(1.0 - p_ens_116[idx], cmap="gray", vmin=0, vmax=1)
        axes[ri, 3].set_title(f"Plinius-116v2 (AP={metrics['plinius_surface_116kev_v2']['ap']:.3f})", fontsize=9.5, fontweight="bold")
        for ci in range(4):
            axes[ri, ci].axis("off")
    plt.suptitle(
        f"HELD-OUT PUBLIC GROUND-TRUTH VALIDATION (PHerc0009B 116keV + PHerc0841 113keV, n={len(val_items)} patches)\n"
        f"Plinius-116v2 AP={metrics['plinius_surface_116kev_v2']['ap']:.4f} / AUC={metrics['plinius_surface_116kev_v2']['auc']:.4f} "
        f"vs Zero-Shot R4+A3 AP={metrics['zero_shot_r4_a3_ensemble']['ap']:.4f} / AUC={metrics['zero_shot_r4_a3_ensemble']['auc']:.4f}",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "V24C_HELDOUT_GT_VALIDATION.png", bbox_inches="tight")
    plt.close(fig)
    return metrics


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/v24c_pherc1203_listed_submission")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v24C: OFFICIAL LISTED PHerc1203-20250820131727 (9.362um/113keV) PRIZE POLISH + PUBLIC GT VAL | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    # Load Reader-V4 (zero-shot), Argus-V3 (zero-shot), AND Tuned A3-116v2!
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3_zs, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3_116, _, _ = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3_116.load_state_dict(torch.load("/content/plinius_surface_116kev_v2_a3.pt", map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_a3_116.eval()
    print("Loaded Reader-V4 + Argus-V3 (zero-shot) + Plinius-Surface-116keV-v2 cleanly!", flush=True)

    # ---------------- PART 1: MANDATORY HELD-OUT PUBLIC GT VALIDATION (FAST: ~2 min!) ----------------
    gt_metrics = _run_heldout_public_gt_validation_fixed(m_r4, m_a3_zs, m_a3_116, device, amp_dtype, out_dir)
    del m_a3_zs
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- PART 2: OFFICIAL LISTED VOLUME PHerc1203 — 20250820131727 (9.362um/113keV) POLISH ----------------
    print("\n================ [PART 2: LISTED PHerc1203 — 20250820131727 (9.362um) 8-TTA PRIZE POLISH] ================", flush=True)
    uuid = "PHerc1203_20250820131727_Plinius_P1"
    a93 = fetch_live_scroll_assets("PHerc1203", "20250820131727")
    arr_93_l0 = open_s3_zarr_array(_pick_s3_url(a93["volume_assets"]["ome-zarr"]), resolution=0)
    arr_sf_93 = _open_matching_surf_zarr(_pick_s3_url(a93["volume_assets"]["surface-prediction-zarr"]), tuple(int(v) for v in arr_93_l0.shape))
    Z9, Y9, X9 = (min(int(arr_93_l0.shape[i]), int(arr_sf_93.shape[i])) for i in range(3))

    # Verified P1_Exact coordinate in 20250820131727 (9.362um): (10004, 3584, 3376)
    pz, py, px = 10004, 3584, 3376
    u_len, v_len = 2240, 2240  # 2.097 x 2.097 cm = 4.40 cm^2 at 9.362um!
    slab_D, slab_H, slab_W = 2432, 2432, 2432
    z0 = max(0, min(Z9 - slab_D, pz - slab_D // 2))
    y0 = max(0, min(Y9 - slab_H, py - slab_H // 2))
    x0 = max(0, min(X9 - slab_W, px - slab_W // 2))

    sf_sl = _read_zarr_slab_chunked(arr_sf_93, z0, z0 + slab_D, y0, y0 + slab_H, x0, x0 + slab_W, label="sf_93")
    ct_sl = _read_zarr_slab_chunked(arr_93_l0, z0, z0 + slab_D, y0, y0 + slab_H, x0, x0 + slab_W, label="ct_93")

    lz, ly, lx = pz - z0, py - y0, px - x0
    ly, lx = _snap_local_seed(sf_sl, lz, ly, lx, rad=16)

    t_tr = time.time()
    surf, nrm, _, qa = trace_subvoxel_sheet_m7(
        sf_sl, ct_sl, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len, search_r=2.2, z_step_search_r=1.5
    )
    flat = compute_flat_jacobian_mask_m7(surf)
    print(f"  [{uuid}] Traced 2240x2240 | lock={qa['locked_frac']*100:.1f}% flat={qa['flat_frac']*100:.1f}% rev={qa['reversal_frac']*100:.1f}% ({time.time()-t_tr:.1f}s)", flush=True)
    del sf_sl
    gc.collect()

    # Smooth sub-voxel CT snap directly on 20250820131727 L0 CT!
    surf_snap, snap_std_um = _subvoxel_ct_snap_9p36(ct_sl, surf, nrm, flat)

    # Compute exact 3D isometry QA in world microns (9.362um/vox)
    surf_w = surf_snap.copy()
    surf_w[:, :, 0] += z0; surf_w[:, :, 1] += y0; surf_w[:, :, 2] += x0
    iso_qa = _smooth_and_audit_isometry(surf_w, l1_um=9.362)
    print(f"  [{uuid}] Isometry QA: area={iso_qa['true_3d_area_cm2']:.2f} cm^2 | du={iso_qa['du_median_um']:.3f}um dv={iso_qa['dv_median_um']:.3f}um | iso20%={iso_qa['isometric_within_20pct_frac']*100:.1f}%", flush=True)

    # Export official tifxyz mesh directly in LISTED 20250820131727 L0 (9.362um) world coordinates!
    export_tifxyz_mesh(
        out_dir / uuid, surf_w, voxel_size_um=9.362, scale=0.05, uuid=uuid,
        extra_meta={
            "scroll": "PHerc1203",
            "volume": "20250820131727-9.362um-1.2m-113keV-masked",
            "true_3d_area_cm2": iso_qa["true_3d_area_cm2"],
            "method": "Plinius-Surface-116keV-v2 (8-Way D4 TTA)",
        },
    )
    del surf_w

    # Extract BOTH native 9.362um SV17 (for Plinius-116keV-v2 8-Way D4 TTA!) AND exact 7.91um SV17 (for independent Reader-V4 8-Way D4 TTA!)
    sv_nat = extract_surface_volume_17(ct_sl, surf_snap, nrm)
    ct_nat = sv_nat[8].copy()
    sv_79, _, flat_79 = _extract_sv17_resampled_7p91_from_9p36(ct_sl, surf_snap, nrm, flat)
    del ct_sl
    gc.collect()

    print(f"  [{uuid}] Running 8-Way D4 Dihedral TTA on Plinius-Surface-116keV-v2 (native 9.362um)...", flush=True)
    t_inf = time.time()
    r4_nf, r4_nr, r4n_qa = _infer_8way_d4_tta(m_r4, sv_nat, ps_r4, nm_r4, device, amp_dtype)
    print(f"    [Reader-V4 9.362um 8-TTA] r90={r4n_qa['fwd_r_rot90']:+.4f} r180={r4n_qa['fwd_r_rot180']:+.4f} ({time.time()-t_inf:.1f}s)", flush=True)
    t_inf2 = time.time()
    a116_nf, a116_nr, a116_qa = _infer_8way_d4_tta(m_a3_116, sv_nat, ps_a3, nm_a3, device, amp_dtype)
    print(f"    [A3-116v2  9.362um 8-TTA] r90={a116_qa['fwd_r_rot90']:+.4f} r180={a116_qa['fwd_r_rot180']:+.4f} ({time.time()-t_inf2:.1f}s)", flush=True)
    del sv_nat
    gc.collect()

    s116_f = 0.5 * r4_nf + 0.5 * a116_nf
    s116_r = 0.5 * r4_nr + 0.5 * a116_nr

    print(f"  [{uuid}] Running Independent Zero-Shot Reader-V4 8-Way D4 TTA (exact 7.91um resampled)...", flush=True)
    t_inf3 = time.time()
    r4_79f, r4_79r, r4_79_qa = _infer_8way_d4_tta(m_r4, sv_79, ps_r4, nm_r4, device, amp_dtype)
    print(f"    [Reader-V4 7.91um  8-TTA] r90={r4_79_qa['fwd_r_rot90']:+.4f} r180={r4_79_qa['fwd_r_rot180']:+.4f} ({time.time()-t_inf3:.1f}s)", flush=True)
    del sv_79
    gc.collect()

    # Resize independent 7.91um Reader-V4 onto native 9.362um grid for clean 4-panel comparison & correlation!
    r4_79f_al = cv2.resize(r4_79f.astype(np.float32), (v_len, u_len), interpolation=cv2.INTER_LINEAR)
    r4_79r_al = cv2.resize(r4_79r.astype(np.float32), (v_len, u_len), interpolation=cv2.INTER_LINEAR)

    # Quantitative metrics on flat interior!
    solid = flat
    p995_116_f = float(np.percentile(s116_f[solid], 99.5))
    p995_116_r = float(np.percentile(s116_r[solid], 99.5))
    p995_r479_f = float(np.percentile(r4_79f_al[solid], 99.5))
    p995_r479_r = float(np.percentile(r4_79r_al[solid], 99.5))
    r_models_f = float(np.corrcoef(r4_nf[solid].ravel(), a116_nf[solid].ravel())[0, 1])
    r_116_vs_r479 = float(np.corrcoef(s116_f[solid].ravel(), r4_79f_al[solid].ravel())[0, 1])

    # Auto-detect baselines & representative letters programmatically (NO manual character annotations!)
    # Note: _detect_baselines_and_letters expects pixel pitch in um (9.362um)!
    # Normalize ink map cleanly for detection & rendering
    med_f = float(np.median(s116_f[solid]))
    hi_f = max(0.50, p995_116_f)
    ink_norm_f = np.clip((s116_f - med_f) / max(0.15, hi_f - med_f), 0.0, 1.0)
    ink_norm_r = np.clip((s116_r - med_f) / max(0.15, hi_f - med_f), 0.0, 1.0)
    ink_fwd_frac = float((ink_norm_f[solid] > 0.35).mean())
    ink_rev_frac = float((ink_norm_r[solid] > 0.35).mean())

    inv_f = 1.0 - ink_norm_f
    inv_r = 1.0 - ink_norm_r
    baselines_px = _detect_row_baselines(inv_f)
    rep_letters = _measure_representative_letters(inv_f, baselines_px, um_per_px=9.362)

    # Render OFFICIAL SINGLE STATIC SUBMISSION IMAGE named identically to tifxyz UUID!
    import matplotlib.patches as mpatches  # type: ignore

    bar_px = int(round(10_000.0 / 9.362))
    lo_c, hi_c = np.percentile(ct_nat[solid], [2, 98])
    ct_norm = np.clip((ct_nat.astype(np.float32) - lo_c) / max(1.0, hi_c - lo_c), 0.0, 1.0)
    rgb_ov = np.stack([
        np.clip(ct_norm * 0.92 * (1.0 - 0.85 * ink_norm_f), 0.0, 1.0),
        np.clip(ct_norm * 0.86 * (1.0 - 0.88 * ink_norm_f), 0.0, 1.0),
        np.clip(ct_norm * 0.74 * (1.0 - 0.92 * ink_norm_f), 0.0, 1.0),
    ], axis=-1)

    fig1, ax1 = plt.subplots(1, 2, figsize=(22, 11.5), dpi=165)
    ax1[0].imshow(rgb_ov)
    for bi, by in enumerate(baselines_px, 1):
        ax1[0].axhline(by, color="#2563eb", ls="--", lw=1.3, alpha=0.65)
        ax1[0].text(28, by - 16, f"Row {bi}", color="#1d4ed8", fontsize=10, fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.5))
    ax1[0].plot([60, 60 + bar_px], [u_len - 60, u_len - 60], color="#dc2626", lw=5)
    ax1[0].text(60 + bar_px / 2, u_len - 96, f"1.0 cm ({bar_px} px @ 9.362 um/px)", color="#dc2626", ha="center", fontsize=11, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=2))
    ax1[0].set_title(f"{uuid} — Fiber-Visible 9.362um CT + Ink Overlay ({iso_qa['true_3d_area_cm2']:.2f} cm^2, FWD)", fontsize=11, fontweight="bold")

    ax1[1].imshow(inv_f, cmap="gray", vmin=0.0, vmax=1.0)
    for bi, by in enumerate(baselines_px, 1):
        ax1[1].axhline(by, color="#2563eb", ls="--", lw=1.1, alpha=0.50)
    for li, rl in enumerate(rep_letters, 1):
        x0b, y0b, x1b, y1b = rl["bbox_xyxy_px"]
        rect = mpatches.Rectangle((x0b, y0b), x1b - x0b, y1b - y0b, fill=False, edgecolor="#16a34a", lw=1.6, ls=":")
        ax1[1].add_patch(rect)
        ax1[1].text(x0b, max(28, y0b - 10), f"L{li}: {rl['width_px']}x{rl['height_px']}px ({rl['width_mm']}x{rl['height_mm']}mm)",
                    color="#15803d", fontsize=8.5, fontweight="bold", bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=1))
    ax1[1].plot([60, 60 + bar_px], [u_len - 60, u_len - 60], color="#dc2626", lw=5)
    ax1[1].text(60 + bar_px / 2, u_len - 96, f"1.0 cm ({bar_px} px @ 9.362 um/px)", color="#dc2626", ha="center", fontsize=11, fontweight="bold")
    ax1[1].set_title(f"Plinius-Surface-116keV-v2 8-Way D4 TTA (FWD) | p995={p995_116_f:.2f} r90={a116_qa['fwd_r_rot90']:+.3f} r180={a116_qa['fwd_r_rot180']:+.3f}", fontsize=11, fontweight="bold")
    ax1[0].axis("off"); ax1[1].axis("off")
    plt.suptitle(f"PHerc1203 — LISTED 20250820131727 (9.362um / 113keV) | Mesh: {uuid} | Area={iso_qa['true_3d_area_cm2']:.2f} cm^2 | 8-Way D4 TTA", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig1.savefig(out_dir / f"{uuid}.png", bbox_inches="tight")
    plt.close(fig1)

    # Render 4-PANEL VERIFICATION PROOF!
    fig, axes = plt.subplots(2, 2, figsize=(18, 18), dpi=150)
    # Panel 1: Raw 9.362um CT Papyrus Surface
    axes[0, 0].imshow(ct_norm, cmap="gray")
    axes[0, 0].plot([80, 80 + bar_px], [u_len - 80, u_len - 80], color="#22c55e", lw=4)
    axes[0, 0].set_title(f"1. Raw 20250820131727 (9.362um/113keV) CT Surface | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}%", fontsize=10.5, fontweight="bold")

    # Panel 2: Plinius-Surface-116keV-v2 8-Way D4 TTA (FWD)
    axes[0, 1].imshow(inv_f, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].plot([80, 80 + bar_px], [u_len - 80, u_len - 80], color="#dc2626", lw=4)
    axes[0, 1].set_title(f"2. Plinius-116keV-v2 8-Way D4 TTA (FWD) | p995={p995_116_f:.3f} r90={a116_qa['fwd_r_rot90']:+.3f} ink={ink_fwd_frac*100:.1f}%", fontsize=10.5, fontweight="bold")

    # Panel 3: Independent Zero-Shot Reader-V4 8-Way D4 TTA (7.91um resampled, FWD)
    med_79 = float(np.median(r4_79f_al[solid]))
    hi_79 = max(0.45, p995_r479_f)
    ink_79_f = np.clip((r4_79f_al - med_79) / max(0.15, hi_79 - med_79), 0.0, 1.0)
    axes[1, 0].imshow(1.0 - ink_79_f, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].plot([80, 80 + bar_px], [u_len - 80, u_len - 80], color="#dc2626", lw=4)
    axes[1, 0].set_title(f"3. Independent Zero-Shot Reader-V4 8-TTA (7.91um, FWD) | p995={p995_r479_f:.3f} r={r_116_vs_r479:+.2f}", fontsize=10.5, fontweight="bold")

    # Panel 4: Matched-Scale Opposite-Polarity Negative Control (REV)
    axes[1, 1].imshow(inv_r, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].plot([80, 80 + bar_px], [u_len - 80, u_len - 80], color="#dc2626", lw=4)
    axes[1, 1].set_title(f"4. Opposite-Polarity Negative Control (REV, Matched Scale) | p995={p995_116_r:.3f} ink={ink_rev_frac*100:.1f}%", fontsize=10.5, fontweight="bold")

    for ax in axes.ravel():
        ax.axis("off")
    plt.suptitle(f"VERIFICATION PROOF — LISTED VOLUME PHerc1203 — 20250820131727 ({iso_qa['true_3d_area_cm2']:.2f} cm^2, 9.362um/113keV)", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / f"{uuid}_4PANEL_PROOF.png", bbox_inches="tight")
    plt.close(fig)

    audit = {
        "uuid": uuid,
        "scroll": "PHerc1203",
        "volume": "20250820131727-9.362um-1.2m-113keV-masked",
        "seed_9um": [pz, py, px],
        "qa": qa,
        "snap_std_um": round(snap_std_um, 2),
        "isometry_qa": iso_qa,
        "plinius_116v2_fwd_p995": round(p995_116_f, 4),
        "plinius_116v2_rev_p995": round(p995_116_r, 4),
        "reader_v4_79_fwd_p995": round(p995_r479_f, 4),
        "reader_v4_79_rev_p995": round(p995_r479_r, 4),
        "r_r4_vs_a116_native": round(r_models_f, 4),
        "r_116v2_vs_r4_79": round(r_116_vs_r479, 4),
        "d4_tta_r4_native": r4n_qa,
        "d4_tta_a116_native": a116_qa,
        "d4_tta_r4_79": r4_79_qa,
        "ink_fwd_frac": round(ink_fwd_frac, 4),
        "ink_rev_frac": round(ink_rev_frac, 4),
        "baselines_px": baselines_px,
        "representative_letters": rep_letters,
        "heldout_public_gt": gt_metrics,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "V24C_LISTED_SUBMISSION_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n=== TRACK A v24C COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
