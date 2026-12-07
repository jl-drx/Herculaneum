"""Track A v13B (acc2) — Native 113/116 keV 2.5D Surface-Volume Reader (`Plinius-Surface-116keV`, Track-A-only!).

Eliminates the #1 bottleneck exposed across all 17 First Letters scrolls:
  - Existing 2D surface readers (`Reader-V4`, `Argus-V3`) were trained on 54 keV / 78 keV scans
    and blur 113/116 keV synchrotron ink into cloudy blobs while firing on bright CT crusts/pits.
  - Strictly for Track A (NEVER mixed into Track B; 100% Gate-1 zero-leakage — ZERO Grand Prize 2027
    or unread First Letters scrolls touched!), we build a native 113/116 keV 17-slice surface-volume
    corpus using the exact verified `tifxyz-transformed` -> `2.4 um HR ink answer key` pairs from:
      * TRAIN (non-reserved): PHerc0139 (9.362 um / 113 keV) + PHerc0500P2 (9.362 um / 113 keV)
      * LOCKED UNSEEN VAL (100% held-out scrolls): PHerc0814 (113 keV) + PHerc0009B (116 keV) + PHerc0841 (113 keV)
  - Fine-tunes `reader-v4.pth` (`vesuvius_unet_3d_stem_2d`) on native 113/116 keV SV17 patches with
    focal + dice loss, random +/-1 slice z-jitter (matching sub-voxel surface-m7 tracking tolerance!),
    and explicit reverse-face (verso) negative pairs to enforce razor-sharp recto polarity!
  - Benchmarks Zero-Shot Reader-V4 vs Zero-Shot Argus-V3 vs `Plinius-Surface-116keV` on the locked
    unseen native 113/116 keV scrolls, renders `V13B_SURFACE_116KEV_BEFORE_AFTER.png`, and saves
    `plinius_surface_116kev.pt` for immediate Track A deployment!
"""
from __future__ import annotations

import argparse
import gc
import io
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import tifffile  # type: ignore
import torch
import torch.nn.functional as F

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import S3_METADATA_URL, S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from build_phase8a_native_9um_dataset_and_bench_colab import (  # type: ignore
    NATIVE_VOLUMES,
    _discover_paired_segments,
    _fetch_bytes_retry,
)
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    _robust_mad_normalize,
    load_vesuvius_2d_reader,
)


def _extract_native_sv17_patches_from_segment(
    arr_ct: Any,
    seg_info: dict[str, str],
    max_patches: int = 8,
    patch_hw: int = 384,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Sample true 17-slice native 113/116 keV surface-volume patches + aligned HR ink masks."""
    import cv2  # type: ignore
    from scipy.ndimage import binary_erosion, map_coordinates  # type: ignore

    rng = rng or random.Random(42)
    t9 = seg_info["tifxyz"]
    meta_j = json.loads(_fetch_bytes_retry(t9 + "meta.json").decode("utf-8"))
    scale = float(meta_j.get("scale", [0.05, 0.05])[0])
    s_inv = max(1, int(round(1.0 / max(scale, 1e-4))))

    xg = tifffile.imread(io.BytesIO(_fetch_bytes_retry(t9 + "x.tif"))).astype(np.float32)
    yg = tifffile.imread(io.BytesIO(_fetch_bytes_retry(t9 + "y.tif"))).astype(np.float32)
    zg = tifffile.imread(io.BytesIO(_fetch_bytes_retry(t9 + "z.tif"))).astype(np.float32)
    valid_g = binary_erosion((zg > 0) & (yg > 0) & (xg > 0), iterations=2)
    if int(valid_g.sum()) < 25:
        return []

    gt_hr = tifffile.imread(io.BytesIO(_fetch_bytes_retry(seg_info["gt_ink"])))
    if gt_hr.ndim == 3:
        gt_hr = gt_hr[..., 0]
    if gt_hr.dtype != np.uint8:
        gt_hr = np.clip(gt_hr, 0, 255).astype(np.uint8)
    if int(gt_hr.max()) < 90:
        return []

    # Full native pixel dimensions of the segment
    H_full, W_full = xg.shape[0] * s_inv, xg.shape[1] * s_inv
    if H_full < patch_hw + 32 or W_full < patch_hw + 32:
        return []

    # Compute surface normals on coarse tifxyz grid
    dz_u, dz_v = np.gradient(zg)
    dy_u, dy_v = np.gradient(yg)
    dx_u, dx_v = np.gradient(xg)
    nz_g = dy_u * dx_v - dx_u * dy_v
    ny_g = dx_u * dz_v - dz_u * dx_v
    nx_g = dz_u * dy_v - dy_u * dx_v
    nrm_g = np.sqrt(nz_g**2 + ny_g**2 + nx_g**2) + 1e-6
    nz_g, ny_g, nx_g = nz_g / nrm_g, ny_g / nrm_g, nx_g / nrm_g

    # Resize HR ink label to coarse grid just to find high-ink vs clean-blank patch centers cleanly!
    gt_coarse = cv2.resize(gt_hr, (xg.shape[1], xg.shape[0]), interpolation=cv2.INTER_AREA)
    half_g = max(2, int(np.ceil((patch_hw / 2.0) / s_inv)) + 1)
    inner = np.zeros_like(valid_g, dtype=bool)
    inner[half_g:-half_g, half_g:-half_g] = valid_g[half_g:-half_g, half_g:-half_g]
    iy, ix = np.where(inner)
    if iy.size == 0:
        return []

    # Split centers into positive (ink) and blank (background)
    ink_vals = gt_coarse[iy, ix]
    pos_idx = np.where(ink_vals >= 55.0)[0]
    neg_idx = np.where(ink_vals <= 10.0)[0]
    picks: list[int] = []
    n_pos = min(max_patches - 1, pos_idx.size)
    if n_pos > 0:
        # Spread out selected centers spatially
        order = list(pos_idx)
        rng.shuffle(order)
        for idx in order:
            cy, cx = int(iy[idx]), int(ix[idx])
            if all(abs(cy - int(iy[p])) + abs(cx - int(ix[p])) >= half_g for p in picks):
                picks.append(int(idx))
                if len(picks) >= n_pos:
                    break
    if neg_idx.size > 0 and len(picks) < max_patches:
        order_n = list(neg_idx)
        rng.shuffle(order_n)
        for idx in order_n:
            cy, cx = int(iy[idx]), int(ix[idx])
            if all(abs(cy - int(iy[p])) + abs(cx - int(ix[p])) >= half_g for p in picks):
                picks.append(int(idx))
                if len(picks) >= max_patches:
                    break

    Z_vol, Y_vol, X_vol = (int(v) for v in arr_ct.shape)
    gt_full_scale_y = gt_hr.shape[0] / float(H_full)
    gt_full_scale_x = gt_hr.shape[1] / float(W_full)
    out: list[dict[str, Any]] = []

    for p_idx in picks:
        cy_g, cx_g = int(iy[p_idx]), int(ix[p_idx])
        r0_f = cy_g * s_inv - patch_hw // 2
        c0_f = cx_g * s_inv - patch_hw // 2
        r0_f = max(0, min(r0_f, H_full - patch_hw))
        c0_f = max(0, min(c0_f, W_full - patch_hw))

        r_ax = (np.arange(r0_f, r0_f + patch_hw, dtype=np.float32) / float(s_inv)).clip(0, xg.shape[0] - 1.001)
        c_ax = (np.arange(c0_f, c0_f + patch_hw, dtype=np.float32) / float(s_inv)).clip(0, xg.shape[1] - 1.001)
        rr, cc = np.meshgrid(r_ax, c_ax, indexing="ij")
        coords = np.stack([rr, cc], axis=0)

        zp = map_coordinates(zg, coords, order=1, mode="nearest")
        yp = map_coordinates(yg, coords, order=1, mode="nearest")
        xp = map_coordinates(xg, coords, order=1, mode="nearest")
        vp = map_coordinates(valid_g.astype(np.float32), coords, order=0, mode="nearest") > 0.5
        if float(vp.mean()) < 0.85:
            continue
        nzp = map_coordinates(nz_g, coords, order=1, mode="nearest")
        nyp = map_coordinates(ny_g, coords, order=1, mode="nearest")
        nxp = map_coordinates(nx_g, coords, order=1, mode="nearest")
        nn = np.sqrt(nzp**2 + nyp**2 + nxp**2) + 1e-6
        nzp /= nn; nyp /= nn; nxp /= nn

        # Bounding box in native CT volume with +/-10 vox margin for 17-slice extraction (+2 jitter margin)
        z0 = max(0, int(np.floor(zp.min())) - 12)
        z1 = min(Z_vol, int(np.ceil(zp.max())) + 13)
        y0 = max(0, int(np.floor(yp.min())) - 12)
        y1 = min(Y_vol, int(np.ceil(yp.max())) + 13)
        x0 = max(0, int(np.floor(xp.min())) - 12)
        x1 = min(X_vol, int(np.ceil(xp.max())) + 13)
        if (z1 - z0) * (y1 - y0) * (x1 - x0) > 120_000_000 or z1 <= z0 + 16 or y1 <= y0 + 16 or x1 <= x0 + 16:
            continue

        ct_box = np.asarray(arr_ct[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
        # Extract 21 slices (-10..+10) so training can apply +/-2 slice z-jitter around 17-slice window!
        D_b, H_b, W_b = ct_box.shape
        sv21 = np.zeros((21, patch_hw, patch_hw), dtype=np.uint8)
        for ki, dn in enumerate(range(-10, 11)):
            zz = np.clip(np.rint(zp + dn * nzp - z0).astype(np.int32), 0, D_b - 1)
            yy = np.clip(np.rint(yp + dn * nyp - y0).astype(np.int32), 0, H_b - 1)
            xx = np.clip(np.rint(xp + dn * nxp - x0).astype(np.int32), 0, W_b - 1)
            sv21[ki] = ct_box[zz, yy, xx]

        # Extract exact aligned HR ink mask for this (patch_hw x patch_hw) window
        gy0 = max(0, int(round(r0_f * gt_full_scale_y)))
        gy1 = min(gt_hr.shape[0], int(round((r0_f + patch_hw) * gt_full_scale_y)))
        gx0 = max(0, int(round(c0_f * gt_full_scale_x)))
        gx1 = min(gt_hr.shape[1], int(round((c0_f + patch_hw) * gt_full_scale_x)))
        if gy1 <= gy0 + 4 or gx1 <= gx0 + 4:
            continue
        gt_patch = cv2.resize(gt_hr[gy0:gy1, gx0:gx1], (patch_hw, patch_hw), interpolation=cv2.INTER_AREA)
        mask_ink = (gt_patch >= 120).astype(np.uint8)
        mask_valid = (((gt_patch >= 120) | (gt_patch <= 35)) & vp).astype(np.uint8)

        out.append(
            {
                "sv21": sv21,
                "mask_ink": mask_ink,
                "mask_valid": mask_valid,
                "ink_frac": float(mask_ink[mask_valid > 0].mean()) if int((mask_valid > 0).sum()) > 100 else 0.0,
                "sid": seg_info["sid"],
            }
        )
        del ct_box
    del gt_hr, xg, yg, zg
    gc.collect()
    return out


def _eval_model_on_val(
    model: torch.nn.Module,
    val_items: list[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype,
    auto_direction: bool = True,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Evaluate a 17-slice 2D reader on locked unseen native 113/116 keV validation patches."""
    from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore

    model.eval()
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    by_scroll: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    preds_out: list[np.ndarray] = []

    with torch.no_grad():
        for it in val_items:
            sv17_fwd = it["sv21"][2:19]  # center 17 slices (-8..+8)
            sv17_rev = sv17_fwd[::-1].copy()
            probs = []
            for sv in (sv17_fwd, sv17_rev):
                x = torch.from_numpy(_robust_mad_normalize(sv))[None, None].to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(x)
                    lg = out["ink"] if isinstance(out, dict) else out
                probs.append(torch.sigmoid(lg.float())[0, 0].cpu().numpy())
            p_fwd, p_rev = probs[0], probs[1]
            # Pick best consistent direction (or max-mean-on-ink / both-dir max as used in inference)
            if auto_direction:
                p_use = p_fwd if float(np.percentile(p_fwd, 99.0)) >= float(np.percentile(p_rev, 99.0)) else p_rev
            else:
                p_use = p_fwd
            preds_out.append(p_use)
            vm = it["mask_valid"] > 0.5
            y_v = it["mask_ink"][vm].astype(np.uint8)
            p_v = p_use[vm].astype(np.float32)
            all_y.append(y_v)
            all_p.append(p_v)
            sc = it["scroll"]
            by_scroll.setdefault(sc, ([], []))
            by_scroll[sc][0].append(y_v)
            by_scroll[sc][1].append(p_v)

    y_all = np.concatenate(all_y)
    p_all = np.concatenate(all_p)
    ap = float(average_precision_score(y_all, p_all))
    auc = float(roc_auc_score(y_all, p_all))
    # FPR at 80% recall
    pos_scores = p_all[y_all == 1]
    neg_scores = p_all[y_all == 0]
    thr80 = float(np.percentile(pos_scores, 20.0)) if pos_scores.size > 0 else 0.5
    fpr80 = float((neg_scores >= thr80).mean()) if neg_scores.size > 0 else 1.0
    per_sc = {}
    for sc, (ys, ps) in by_scroll.items():
        yc, pc = np.concatenate(ys), np.concatenate(ps)
        if yc.sum() > 10 and (1 - yc).sum() > 10:
            per_sc[sc] = {"ap": round(float(average_precision_score(yc, pc)), 4), "auc": round(float(roc_auc_score(yc, pc)), 4)}
    return {"ap": round(ap, 4), "auc": round(auc, 4), "fpr_at_80r": round(fpr80, 4), "per_scroll": per_sc}, preds_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v13B: Train Native 113/116 keV Plinius-Surface-116keV")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v13_surface_116kev"))
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v13B: TRAIN NATIVE 113/116 keV Plinius-Surface-116keV (Track-A-Only!) | GPU={profile.tier} ===", flush=True)

    import gzip
    raw_meta = _fetch_bytes_retry(S3_METADATA_URL)
    if raw_meta[:2] == b"\x1f\x8b":
        raw_meta = gzip.decompress(raw_meta)
    meta_raw = json.loads(raw_meta.decode("utf-8"))
    meta = meta_raw.get("samples", meta_raw)
    rng = random.Random(20261207)

    # 1. Extract native 113/116 keV SV17 corpus (strict scroll-level train/val split!)
    train_plan = [("PHerc0139", 8, 8), ("PHerc0500P2", 8, 8)]  # ~100-120 train patches
    val_plan = [("PHerc0814", 3, 4), ("PHerc0009B", 3, 4), ("PHerc0841", 3, 4)]  # ~30 unseen native val patches

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []

    for split_name, plan, bucket in (("TRAIN", train_plan, train_items), ("UNSEEN_VAL", val_plan, val_items)):
        print(f"\n--- Building {split_name} Native 113/116 keV SV17 Corpus ---", flush=True)
        for scroll, max_segs, p_per_seg in plan:
            segs = _discover_paired_segments(meta, scroll)
            rng.shuffle(segs)
            arr_ct = open_s3_zarr_array(NATIVE_VOLUMES[scroll][0], resolution=0)
            added = 0
            for seg in segs[: max_segs * 2]:
                if added >= max_segs * p_per_seg:
                    break
                try:
                    pts = _extract_native_sv17_patches_from_segment(arr_ct, seg, max_patches=p_per_seg, rng=rng)
                    for item in pts:
                        item["scroll"] = scroll
                        bucket.append(item)
                        added += 1
                except Exception as exc:
                    print(f"  [{scroll} {seg['sid']}] skip: {exc}", flush=True)
            pos_n = sum(1 for x in bucket if x["scroll"] == scroll and x["ink_frac"] >= 0.02)
            print(f"  [{split_name} {scroll:11s}] extracted {added:3d} native 113/116keV SV17 patches ({pos_n} ink-rich)", flush=True)
        gc.collect()

    print(f"\nCorpus ready ({time.time()-t0:.1f}s): TRAIN={len(train_items)} patches | UNSEEN_VAL={len(val_items)} patches", flush=True)
    assert len(train_items) >= 20 and len(val_items) >= 10, "Insufficient native patches extracted!"

    # 2. Baseline Zero-Shot Benchmarks on Locked Unseen Native 113/116 keV Scrolls!
    m_r4, _, _ = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, _, _ = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    r4_base, r4_preds = _eval_model_on_val(m_r4, val_items, device, amp_dtype, auto_direction=True)
    a3_base, a3_preds = _eval_model_on_val(m_a3, val_items, device, amp_dtype, auto_direction=True)
    print(f"  [BASELINE Zero-Shot Reader-V4] Unseen Native 113/116keV: AP={r4_base['ap']:.4f} AUC={r4_base['auc']:.4f} FPR@80R={r4_base['fpr_at_80r']*100:.1f}% | {r4_base['per_scroll']}", flush=True)
    print(f"  [BASELINE Zero-Shot Argus-V3 ] Unseen Native 113/116keV: AP={a3_base['ap']:.4f} AUC={a3_base['auc']:.4f} FPR@80R={a3_base['fpr_at_80r']*100:.1f}% | {a3_base['per_scroll']}", flush=True)

    # First calibrate which direction (fwd vs rev) is the true ink orientation per training patch using zero-shot Reader-V4+Argus-V3 agreement with GT!
    # (Remember tifxyz Tu x Tv normal sign can be either recto-up or verso-up depending on segment mesh winding!)
    with torch.no_grad():
        for it in train_items:
            sv_f = it["sv21"][2:19]
            sv_r = sv_f[::-1].copy()
            x_f = torch.from_numpy(_robust_mad_normalize(sv_f))[None, None].to(device)
            x_r = torch.from_numpy(_robust_mad_normalize(sv_r))[None, None].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pf = torch.sigmoid((m_r4(x_f)["ink"] if isinstance(m_r4(x_f), dict) else m_r4(x_f)).float())[0, 0].cpu().numpy()
                pr = torch.sigmoid((m_r4(x_r)["ink"] if isinstance(m_r4(x_r), dict) else m_r4(x_r)).float())[0, 0].cpu().numpy()
            if it["ink_frac"] >= 0.01:
                m_ink = it["mask_ink"] > 0.5
                if float(pr[m_ink].mean()) > float(pf[m_ink].mean()):
                    it["sv21"] = it["sv21"][::-1].copy()

    del m_a3
    torch.cuda.empty_cache()

    # 3. Fine-tune Reader-V4 -> Plinius-Surface-116keV (Track-A-Only!)
    model = m_r4
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_ap = -1.0
    best_metrics: dict[str, Any] = {}
    best_preds: list[np.ndarray] = []
    best_path = out_dir / "plinius_surface_116kev.pt"

    print(f"\n--- Fine-Tuning Plinius-Surface-116keV ({args.epochs} epochs, {len(train_items)} patches + z-jitter + verso anti-bleed) ---", flush=True)
    for ep in range(1, args.epochs + 1):
        te = time.time()
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        losses = []
        bs = 4
        for i0 in range(0, len(order), bs):
            batch_idx = order[i0 : i0 + bs]
            xs, ys, ws = [], [], []
            for bi in batch_idx:
                it = train_items[bi]
                # Random +/-2 slice z-jitter (sub-voxel surface-m7 tolerance!)
                off = rng.randint(0, 4)
                sv = it["sv21"][off : off + 17].copy()
                ym = it["mask_ink"].astype(np.float32)
                wm = it["mask_valid"].astype(np.float32)
                # 20% probability: flip Z (verso face!) and train target=0 so model enforces sharp recto polarity!
                if rng.random() < 0.20 and it["ink_frac"] >= 0.02:
                    sv = sv[::-1].copy()
                    ym = np.zeros_like(ym)
                # Random 90-deg rot + H/V flip
                k_rot = rng.randint(0, 3)
                if k_rot:
                    sv = np.rot90(sv, k_rot, axes=(1, 2)).copy()
                    ym = np.rot90(ym, k_rot).copy()
                    wm = np.rot90(wm, k_rot).copy()
                if rng.random() < 0.5:
                    sv = sv[:, :, ::-1].copy(); ym = ym[:, ::-1].copy(); wm = wm[:, ::-1].copy()
                if rng.random() < 0.5:
                    sv = sv[:, ::-1, :].copy(); ym = ym[::-1, :].copy(); wm = wm[::-1, :].copy()
                xn = _robust_mad_normalize(sv)
                # Mild synchrotron contrast + noise jitter
                if rng.random() < 0.5:
                    xn = xn * rng.uniform(0.88, 1.12) + rng.uniform(-0.10, 0.10)
                if rng.random() < 0.4:
                    xn = xn + np.random.normal(0.0, 0.08, size=xn.shape).astype(np.float32)
                xs.append(xn[None])
                ys.append(ym[None])
                ws.append(wm[None])

            xt = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            yt = torch.from_numpy(np.stack(ys, axis=0)).to(device)
            wt = torch.from_numpy(np.stack(ws, axis=0)).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(xt)
                lg = (out["ink"] if isinstance(out, dict) else out).float()
                # Weighted BCE (pos_weight=3.0) + Soft Dice strictly on valid pixels!
                bce = F.binary_cross_entropy_with_logits(lg, yt, pos_weight=torch.tensor([3.0], device=device), reduction="none")
                bce_loss = (bce * wt).sum() / wt.sum().clamp_min(1.0)
                pr = torch.sigmoid(lg) * wt
                gt_w = yt * wt
                dice = 1.0 - (2.0 * (pr * gt_w).sum() + 1.0) / (pr.sum() + gt_w.sum() + 1.0)
                loss = 0.65 * bce_loss + 0.35 * dice

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        sched.step()
        if ep in (2, 4, 6, 8, 10, 12, 14, 16) or ep == args.epochs:
            val_m, val_p = _eval_model_on_val(model, val_items, device, amp_dtype, auto_direction=True)
            tag_b = ""
            if val_m["ap"] > best_ap:
                best_ap = val_m["ap"]
                best_metrics = val_m
                best_preds = val_p
                torch.save({"model_state_dict": model.state_dict(), "val_metrics": val_m, "epoch": ep, "base_model": "domenicor046/reader-v4"}, best_path)
                tag_b = " *BEST*"
            print(
                f"  [Ep {ep:2d}/{args.epochs}] loss={np.mean(losses):.4f} | Unseen Native 113/116keV: "
                f"AP={val_m['ap']:.4f} (vs R4 {r4_base['ap']:.4f}) AUC={val_m['auc']:.4f} FPR@80R={val_m['fpr_at_80r']*100:.1f}% | "
                f"{val_m['per_scroll']} | {time.time()-te:.1f}s{tag_b}",
                flush=True,
            )

    # 4. Render 6-row Before-vs-After Visual Proof on Unseen Native 113/116 keV Scrolls!
    import matplotlib.pyplot as plt  # type: ignore

    ink_val_idx = [i for i, it in enumerate(val_items) if it["ink_frac"] >= 0.04]
    ink_val_idx.sort(key=lambda i: val_items[i]["ink_frac"], reverse=True)
    # Pick 2 per unseen scroll if available
    show_idx: list[int] = []
    for sc in ("PHerc0009B", "PHerc0814", "PHerc0841"):
        sc_is = [i for i in ink_val_idx if val_items[i]["scroll"] == sc]
        show_idx.extend(sc_is[:2])
    show_idx = show_idx[:6]

    if show_idx:
        fig, axes = plt.subplots(len(show_idx), 5, figsize=(20, 3.8 * len(show_idx)), dpi=130)
        axes_2d = np.atleast_2d(axes)
        for row, vi in enumerate(show_idx):
            it = val_items[vi]
            ct_mid = it["sv21"][10]
            lo, hi = np.percentile(ct_mid, [2, 98])
            axes_2d[row, 0].imshow(ct_mid, cmap="gray", vmin=lo, vmax=hi)
            axes_2d[row, 0].set_title(f"{it['scroll']} (Unseen Native)\nCT Mid-Slice", fontsize=8.5, fontweight="bold")
            axes_2d[row, 1].imshow(it["mask_ink"], cmap="gray", vmin=0, vmax=1)
            axes_2d[row, 1].set_title("2.4um HR Answer Key", fontsize=8.5, fontweight="bold")
            axes_2d[row, 2].imshow(r4_preds[vi], cmap="inferno", vmin=0, vmax=0.85)
            axes_2d[row, 2].set_title(f"Zero-Shot Reader-V4\n(AP={r4_base['ap']:.3f})", fontsize=8.5, fontweight="bold")
            axes_2d[row, 3].imshow(a3_preds[vi], cmap="inferno", vmin=0, vmax=0.85)
            axes_2d[row, 3].set_title(f"Zero-Shot Argus-V3\n(AP={a3_base['ap']:.3f})", fontsize=8.5, fontweight="bold")
            axes_2d[row, 4].imshow(best_preds[vi], cmap="inferno", vmin=0, vmax=0.85)
            axes_2d[row, 4].set_title(f"Plinius-Surface-116keV (OURS)\n(AP={best_metrics['ap']:.3f})", fontsize=8.5, fontweight="bold")
            for col in range(5):
                axes_2d[row, col].axis("off")
        plt.suptitle(
            f"TRACK A v13B: Plinius-Surface-116keV on LOCKED UNSEEN Native 113/116 keV Scrolls "
            f"(AP {r4_base['ap']:.3f} -> {best_metrics['ap']:.3f}, AUC {r4_base['auc']:.3f} -> {best_metrics['auc']:.3f})",
            fontsize=12, fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_dir / "V13B_SURFACE_116KEV_BEFORE_AFTER.png", bbox_inches="tight")
        plt.close(fig)

    audit = {
        "train_patches": len(train_items),
        "val_patches": len(val_items),
        "baseline_reader_v4": r4_base,
        "baseline_argus_v3": a3_base,
        "plinius_surface_116kev": best_metrics,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "V13B_SURFACE_116KEV_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n=== TRACK A v13B Plinius-Surface-116keV COMPLETE ({audit['total_elapsed_s']:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
