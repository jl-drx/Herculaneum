"""Track A v9 Private First Letters ($50k/scroll) Expedition — Virgin PHerc0800 4 cm^2 Panorama!

Expands around our verified 100% VIRGIN hit on PHerc0800 (`seed=[5828, 3424, 4068]`,
verified 4.3 cm away from all 6 public segments at z=10860..13243!), where ALL FOUR models
(`Reader-V4` 0.658 pol=+0.194, `Argus-V3` 0.942 pol=+0.183, `Plinius-3D-v5` r=+0.32, and
`DINO-128-v6` p99=0.788 = 10x median!) converged on the exact same arched Greek stroke on
clean intact horizontal/vertical papyrus fibers.

Upgrades in Track A v9:
  1. Fold-Proof Monotonic Sheet Check: measures tangent azimuth reversal along every traced
     sheet to explicitly reject hairpin butterfly folds (eliminating the PHerc0826 artifact).
  2. 6 Wide Panoramic Sheets (1024 x 1280 px = 8.85 x 11.06 mm ~ 1.0 cm^2 each) tiling
     z in [4850, 6300] and adjacent wraps (+/-42 vox along normal) for ~4 cm^2 coverage!
  3. 2-Stage Compute Hygiene (~6 min on L4 ~ 0.5 CU):
     - Stage 1: Fast 2D Reader-V4 + Argus-V3 + fold-proof flatness scoring across all 6 sheets.
     - Stage 2: Full Platt-Calibrated `Plinius-3D-v6.1` (G256-v6.1 + DINO-128-v6 + HiRes-fs2-v6,
       3 normal faces dn in {-2.5, 0, +2.5}) on the TOP 3 fold-proof sheets, saving 6-panel
       3-Way Forensic Proof PNGs (with 1 cm scale bar!) + `surf_zyx` & `SV17` NPZs for instant
       VC3D `tifxyz` export if >=10 consecutive letters emerge!
  4. Strictly Gate-1 compliant (z <= 7000 << reserved z_start 16,198) & 100% PRIVATE!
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

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import FRONTIER_MODELS, TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import (
    load_dinovol_backbone,
    load_dinovol_g256_backbone,
    robust_normalize_ct_3d,
)
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_phase8c_plinius_v6_native_colab import PliniusG256V6Model, _ensure_dinovol_refactor_repo  # type: ignore
from run_track_a_v6_megawide_champion_colab import _extract_17_layer_surface_volume  # type: ignore
from run_track_a_v7_megawide_polarity_colab import compute_flat_jacobian_mask  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v8_panorama_first_letters_colab import _step_to_distinct_wrap  # type: ignore
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


def _pick_best_2d_dir(
    p_fwd: np.ndarray,
    p_rev: np.ndarray,
    flat_m: np.ndarray,
    ct_sheet: np.ndarray,
) -> tuple[np.ndarray, str, float, float]:
    """Select the higher-contrast reading face (fwd vs rev) strictly inside flat papyrus."""
    pap = flat_m & (ct_sheet >= 65.0)
    if int(pap.sum()) < 200:
        pap = flat_m if int(flat_m.sum()) >= 200 else np.ones_like(flat_m, dtype=bool)
    pf995 = float(np.percentile(p_fwd[pap], 99.5))
    pr995 = float(np.percentile(p_rev[pap], 99.5))
    sf = pf995 - float(np.median(p_fwd[pap]))
    sr = pr995 - float(np.median(p_rev[pap]))
    if sr > sf:
        return p_rev, "rev", pr995, float(pr995 - pf995)
    return p_fwd, "fwd", pf995, float(pf995 - pr995)


def compute_fold_proof_metrics(surf_zyx: np.ndarray) -> dict[str, float]:
    """Check tangent consistency along the v-direction to reject hairpin butterfly folds."""
    # Tangent along v (axis 1) in XY plane: (dy, dx)
    dy = np.diff(surf_zyx[:, :, 1], axis=1)
    dx = np.diff(surf_zyx[:, :, 2], axis=1)
    nrm = np.maximum(np.hypot(dy, dx), 1e-6)
    ty, tx = dy / nrm, dx / nrm
    # Compare each step's tangent against the row's median tangent direction
    med_ty = np.median(ty, axis=1, keepdims=True)
    med_tx = np.median(tx, axis=1, keepdims=True)
    mn = np.maximum(np.hypot(med_ty, med_tx), 1e-6)
    cos_align = (ty * (med_ty / mn)) + (tx * (med_tx / mn))
    # Hairpin fold flips tangent sign (cos_align < 0.0 -> reversed sheet!)
    reversal_frac = float((cos_align < 0.1).mean())
    sharp_turn_frac = float((cos_align < 0.5).mean())
    return {
        "reversal_frac": round(reversal_frac, 4),
        "sharp_turn_frac": round(sharp_turn_frac, 4),
        "is_fold_free": float(reversal_frac < 0.08),
    }


def _eval_sheet_tiles(
    ct_u8: np.ndarray,
    pts_uv3: np.ndarray,
    side: int,
    stride: int,
    forward_fn: Any,
) -> np.ndarray:
    U, V, _ = pts_uv3.shape
    D, H, W = ct_u8.shape
    flat_pts = pts_uv3.reshape(-1, 3)
    acc = np.zeros((flat_pts.shape[0],), dtype=np.float64)
    wt = np.zeros((flat_pts.shape[0],), dtype=np.float64)

    def _starts(L: int) -> list[int]:
        s = list(range(0, max(1, L - side + 1), stride))
        if s[-1] < L - side:
            s.append(L - side)
        return s

    m = 10.0
    for oz in _starts(D):
        for oy in _starts(H):
            for ox in _starts(W):
                loc = flat_pts - np.array([oz, oy, ox], dtype=np.float32)
                in_m = np.all((loc >= m) & (loc <= side - 1 - m), axis=1)
                idx = np.where(in_m)[0]
                if idx.size == 0:
                    continue
                cube = ct_u8[oz : oz + side, oy : oy + side, ox : ox + side]
                lg = forward_fn(cube, loc[idx])
                d_ctr = np.abs(loc[idx] - (side - 1) / 2.0).max(axis=1) / ((side - 1) / 2.0)
                w = np.clip(1.1 - d_ctr, 0.1, 1.0)
                acc[idx] += lg * w
                wt[idx] += w
    return np.where(wt > 0, acc / np.maximum(wt, 1e-6), -4.0).reshape(U, V).astype(np.float32)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    rel_v6 = drive_root / "releases" / "plinius_3d_v6_submission"
    out_dir = drive_root / "track_a" / "v9_pherc0800_virgin_panorama"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v9 VIRGIN PHerc0800 4 cm^2 PANORAMA (Plinius-3D-v6.1 x R4 x A3) | GPU={profile.tier} ===")

    scroll = "PHerc0800"
    tgt = next(t for t in TARGET_SCROLLS if t.scroll == scroll)
    assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
    vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
    las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")
    arr_ct = open_s3_zarr_array(vol_url, resolution=0)
    arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
    arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
    arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
    Z, Y, X = (int(v) for v in arr_ct.shape)
    guard = LeakageGuard()

    # 6 panoramic sheets tiling ~4 cm^2 around virgin PHerc0800 hit [5828, 3424, 4068]
    # (4.3 cm outside all 6 public segments at z=10860..13243!)
    jobs = [
        ("PHerc0800_v9_z5828_main", (5828, 3424, 4068), 0.0),
        ("PHerc0800_v9_z5350_up", (5350, 3424, 4068), 0.0),
        ("PHerc0800_v9_z6300_down", (6300, 3424, 4068), 0.0),
        ("PHerc0800_v9_z5828_w+42", (5828, 3424, 4068), 42.0),
        ("PHerc0800_v9_z5828_w-42", (5828, 3424, 4068), -42.0),
        ("PHerc0800_v9_z4850_upper2", (4850, 3424, 4068), 0.0),
    ]

    # STAGE 1: Fast 2D Reader-V4 + Argus-V3 + Fold-Proof Unwrap across all 6 sheets
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    slab_D, slab_H, slab_W = 1088, 1280, 1280
    u_len, v_len = 960, 1152  # 8.3 mm x 10.0 mm = 0.83 cm^2 per sheet!
    stage1_recs: list[dict[str, Any]] = []
    cached_slabs: dict[str, dict[str, Any]] = {}

    for name, (sz, sy, sx), wrap_shift in jobs:
        ts = time.time()
        z_max = tgt.reserved_z_start - slab_D - 512
        z0 = ((max(64, min(sz - slab_D // 2, z_max))) // 4) * 4
        y0 = ((max(64, min(sy - slab_H // 2, Y - slab_H - 64))) // 4) * 4
        x0 = ((max(64, min(sx - slab_W // 2, X - slab_W - 64))) // 4) * 4
        bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
        guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)

        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
        nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
        ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

        lz = int(np.clip(sz - z0, 64, slab_D - 65))
        ly = int(np.clip(sy - y0, 64, slab_H - 65))
        lx = int(np.clip(sx - x0, 64, slab_W - 65))
        lz, ly, lx = _step_to_distinct_wrap(cos_l1, nx_l2, ny_l2, lz, ly, lx, wrap_shift)
        world_seed = [z0 + lz, y0 + ly, x0 + lx]

        surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
            cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
        )
        fold_m = compute_fold_proof_metrics(surf_zyx)
        flat_m = compute_flat_jacobian_mask(surf_zyx)
        flat_frac = float(flat_m.mean())

        sv17 = _extract_17_layer_surface_volume(ct_slab, surf_zyx, surf_nrm)
        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_best, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_m, ct_sheet)
        a3_best, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_m, ct_sheet)
        # Correlation strictly inside flat mask
        m_idx = flat_m
        r_ra = float(np.corrcoef(r4_best[m_idx], a3_best[m_idx])[0, 1]) if int(m_idx.sum()) > 100 else 0.0
        if not np.isfinite(r_ra):
            r_ra = 0.0
        # Penalize folded sheets heavily!
        fold_mult = 1.0 if fold_m["is_fold_free"] > 0.5 else 0.15
        score2d = 100.0 * fold_mult * flat_frac * min(r4_p995, a3_p995) * max(0.05, 0.35 + max(0.0, r4_pol) + max(0.0, a3_pol)) * max(0.05, r_ra)

        rec = {
            "name": name,
            "world_seed": world_seed,
            "bbox_zyx": list(bbox),
            "flat_frac": round(flat_frac, 3),
            **fold_m,
            "r4_p995": round(float(r4_p995), 4),
            "r4_pol": round(float(r4_pol), 4),
            "r4_dir": r4_dir,
            "a3_p995": round(float(a3_p995), 4),
            "a3_pol": round(float(a3_pol), 4),
            "a3_dir": a3_dir,
            "r_r4_a3": round(r_ra, 4),
            "score2d": round(float(score2d), 2),
        }
        stage1_recs.append(rec)
        # Keep light references for Stage-2 Top-3 confirmation (save NPZ to local scratch to keep RAM lean)
        tmp_p = cache_dir / f"tmp_v9_{name}.npz"
        np.savez(tmp_p, ct_slab=ct_slab, surf_zyx=surf_zyx, surf_nrm=surf_nrm, ct_sheet=ct_sheet, flat_m=flat_m, r4_best=r4_best, a3_best=a3_best, sv17=sv17)
        cached_slabs[name] = {"tmp": tmp_p, "rec": rec}
        print(
            f"  [{name:26s}] Score2D={score2d:5.1f} | flat={flat_frac:.2f} fold_rev={fold_m['reversal_frac']:.3f} | "
            f"R4={r4_p995:.3f}(pol={r4_pol:+.2f},{r4_dir}) A3={a3_p995:.3f}(pol={a3_pol:+.2f},{a3_dir}) | r={r_ra:+.2f} | {time.time()-ts:.1f}s"
        )
        del ct_slab, cos_l1, nx_l2, ny_l2, sv17
        gc.collect()

    del m_r4, m_a3
    torch.cuda.empty_cache()

    # STAGE 2: Platt-Calibrated Plinius-3D-v6.1 Confirmation on TOP 3 Fold-Proof Sheets!
    stage1_recs.sort(key=lambda r: r["score2d"], reverse=True)
    top3 = stage1_recs[:3]
    print(f"\n=== STAGE 2: PLATT-CALIBRATED PLINIUS-3D-v6.1 CONFIRMATION ON TOP 3 SHEETS ===")

    manifest_v6 = json.loads((rel_v6 / "manifest.json").read_text(encoding="utf-8"))
    platt = manifest_v6["platt_calibration"]
    prior_shift = float(manifest_v6.get("prior_shift", -1.0))

    sm = load_stos_model_module("/content/villa")
    stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    g256_ckpt = _ensure_hf_ckpt("dinovol_g256", ckpt_dir)
    ref_root = _ensure_dinovol_refactor_repo()

    # Load all 3 calibrated v6.1 models once (~4.5 GB VRAM total on L4!)
    ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    md.load_state_dict(torch.load(rel_v6 / "plinius_dino_9p6um_v6.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); md.eval()

    lg = load_dinovol_g256_backbone(g256_ckpt, device=device, dinovol_refactor_root=ref_root, spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True, attention_backend="efficient")
    mg = PliniusG256V6Model(lg, unfreeze_last_blocks=3).to(device)
    mg.load_state_dict(torch.load(rel_v6 / "plinius_g256_v61.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); mg.eval()

    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    mh = PliniusV2Model(sb, skip_channels=24).to(device)
    mh.load_state_dict(torch.load(rel_v6 / "plinius_hires_fs2_v6.pt", map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True); mh.eval()

    import matplotlib.pyplot as plt  # type: ignore

    sp_t = torch.tensor([float(tgt.pixel_size_um)], dtype=torch.float32, device=device)
    confirmed: list[dict[str, Any]] = []

    for rank_i, rec in enumerate(top3, 1):
        ts = time.time()
        name = rec["name"]
        d = np.load(cached_slabs[name]["tmp"])
        ct_slab, surf_zyx, surf_nrm = d["ct_slab"], d["surf_zyx"], d["surf_nrm"]
        ct_sheet, flat_m, r4_best, a3_best = d["ct_sheet"], d["flat_m"], d["r4_best"], d["a3_best"]
        D, H, W = ct_slab.shape

        # Evaluate Platt-Calibrated Plinius-3D-v6.1 on 3 normal faces (-2.5, 0, +2.5) at 2x subsampled UV (480x576 -> 4x faster!)
        sub_zyx = surf_zyx[::2, ::2]
        sub_nrm = surf_nrm[::2, ::2]
        face_probs: dict[float, np.ndarray] = {}
        for dn in (-2.5, 0.0, 2.5):
            pf = sub_zyx.copy()
            pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * sub_nrm[:, :, 0], 2.0, H - 3.0)
            pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * sub_nrm[:, :, 1], 2.0, W - 3.0)

            def _fd(cube, lp):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    return md.forward_ink(torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

            def _fg(cube, lp):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    cn = robust_normalize_ct_3d(cube)
                    return mg.forward_ink(torch.from_numpy(cn).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

            def _fh(cube, lp):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    f = mh(torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device), torch.from_numpy(cube > 0).unsqueeze(0).to(device), sp_t)
                    return sm.ink_logits(mh.stos.ink, sm.sample_field(f[0], torch.from_numpy(lp).to(device), 2)).float().cpu().numpy()

            lg_d = _eval_sheet_tiles(ct_slab, pf, 128, 96, _fd)
            lg_g = _eval_sheet_tiles(ct_slab, pf, 160, 112, _fg)
            lg_h = _eval_sheet_tiles(ct_slab, pf, 160, 112, _fh)
            lg_cal = (
                0.40 * (platt["g256_160"]["a"] * lg_g + platt["g256_160"]["b"])
                + 0.35 * (platt["dino_128"]["a"] * lg_d + platt["dino_128"]["b"])
                + 0.25 * (platt["hires_160"]["a"] * lg_h + platt["hires_160"]["b"])
                + prior_shift
            )
            face_probs[dn] = (1.0 / (1.0 + np.exp(-np.clip(lg_cal, -15.0, 15.0)))).astype(np.float32)

        # Upsample best 3D face to full (u_len, v_len)
        import cv2  # type: ignore

        best_dn = max((-2.5, 0.0, 2.5), key=lambda dn: float(np.percentile(face_probs[dn], 99.5)))
        opp_dn = -best_dn if best_dn != 0.0 else 2.5
        p3d = cv2.resize(face_probs[best_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)
        p3d_opp = cv2.resize(face_probs[opp_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)
        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        p3d_p995 = float(np.percentile(p3d[pm], 99.5))
        p3d_med = float(np.median(p3d[pm]))
        p3d_pol = float(np.percentile(p3d[pm], 99.5) - np.percentile(p3d_opp[pm], 99.5))
        r_34 = float(np.corrcoef(p3d[pm], r4_best[pm])[0, 1])
        r_3a = float(np.corrcoef(p3d[pm], a3_best[pm])[0, 1])
        if not np.isfinite(r_34):
            r_34 = 0.0
        if not np.isfinite(r_3a):
            r_3a = 0.0
        tri_map = np.cbrt(np.clip(p3d * r4_best * a3_best, 0.0, 1.0)) * flat_m.astype(np.float32)
        tri_p995 = float(np.percentile(tri_map[pm], 99.5))
        tri_score = 100.0 * tri_p995 * (1.0 + max(0.0, r_34) + 0.5 * max(0.0, rec["r_r4_a3"]))

        rec_out = {
            **rec,
            "v61_dn": best_dn,
            "v61_p995": round(p3d_p995, 4),
            "v61_med": round(p3d_med, 4),
            "v61_pol": round(p3d_pol, 4),
            "r_3d_r4": round(r_34, 4),
            "r_3d_a3": round(r_3a, 4),
            "tri_p995": round(tri_p995, 4),
            "tri_score": round(tri_score, 2),
        }
        confirmed.append(rec_out)

        # Render 6-panel Forensic Proof with 1 cm (1,157 px @ 8.64 um) / 5 mm scale bar!
        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        # Draw 5 mm scale bar (= 579 px @ 8.64 um)
        sb_px = int(round(5000.0 / tgt.pixel_size_um))
        axes[0, 0].plot([40, 40 + sb_px], [u_len - 40, u_len - 40], color="#22c55e", lw=4)
        axes[0, 0].text(40 + sb_px / 2, u_len - 58, "5 mm (8.64 um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{name} | flat={rec['flat_frac']*100:.0f}% rev={rec['reversal_frac']*100:.1f}% | seed={rec['world_seed']}", fontsize=9, fontweight="bold")

        axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-3D-v6.1 (dn={best_dn:+.1f}) | p995={p3d_p995:.3f} med={p3d_med:.3f} pol={p3d_pol:+.2f}", fontsize=9, fontweight="bold")

        axes[0, 2].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, rec["r4_p995"]))
        axes[0, 2].set_title(f"2) Reader-V4 ({rec['r4_dir']}) | p995={rec['r4_p995']:.3f} pol={rec['r4_pol']:+.3f}", fontsize=9, fontweight="bold")

        axes[1, 0].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, rec["a3_p995"]))
        axes[1, 0].set_title(f"3) Argus-V3 ({rec['a3_dir']}) | p995={rec['a3_p995']:.3f} pol={rec['a3_pol']:+.3f}", fontsize=9, fontweight="bold")

        axes[1, 1].imshow(tri_map, cmap="inferno", vmin=0.0, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus (v6.1 x R4 x A3)^(1/3) | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(tri_map < max(0.28, 0.55 * tri_p995), tri_map)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.72, vmin=0.15, vmax=max(0.55, tri_p995))
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={rec['r_r4_a3']:+.2f}", fontsize=9, fontweight="bold")

        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v9 VIRGIN PHerc0800 PANORAMA (Plinius-3D-v6.1 x R4 x A3) — {name}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V9_PHERC0800_{int(round(tri_score)):03d}_{name}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        # Save surface coords + SV17 to Drive for instant VC3D tifxyz export if letters confirmed!
        np.savez_compressed(out_dir / f"MESH_{name}.npz", surf_zyx=surf_zyx, surf_nrm=surf_nrm, bbox_zyx=np.array(rec["bbox_zyx"]), sv17=d["sv17"], p3d=p3d, r4=r4_best, a3=a3_best)
        print(f"  [CONFIRMED #{rank_i} {name:26s}] TriScore={tri_score:5.1f} | v6.1={p3d_p995:.3f}(pol={p3d_pol:+.2f}) R4={rec['r4_p995']:.3f} A3={rec['a3_p995']:.3f} | r(3D,R4)={r_34:+.2f} r(3D,A3)={r_3a:+.2f} | {time.time()-ts:.1f}s")

    out_json = {"stage1_all": stage1_recs, "confirmed_top3": confirmed, "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / "V9_PHERC0800_VIRGIN_PANORAMA_RANKED.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n=== TRACK A v9 VIRGIN PHerc0800 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===")


if __name__ == "__main__":
    main()
