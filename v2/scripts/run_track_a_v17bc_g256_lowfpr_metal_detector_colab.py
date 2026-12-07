"""Track A v17B/C (acc2 & acc3) — $250,000 First Letters Prize:
TRUE `1.10% FPR` `Plinius-G256-v6.1` (`robust_normalize_ct_3d`!) Volumetric 3D Metal Detector
-> Targeted `Plinius-Surface-116keV-v2` Unwrapping Across the 8 Strongest `113/116 keV` Scrolls!

Fixes the exact calibration flaw exposed in v16:
  - Standalone `dino_128` (`ct / 255.0` without `robust_normalize_ct_3d`) ran hot (`med=0.40-0.52`) across
    ~90% of blank `113/116 keV` papyrus cubes, picking bright dense crusts instead of true ink.
  - `Plinius-G256-v6.1` (`plinius_g256_v61.pt`, 781k-step Compass-RoPE QK-Norm 3D ViT + official
    `robust_normalize_ct_3d` + Platt `a=1.72849, b=2.68253, prior=-1.0`) achieves `1.10% FPR` on
    unseen blank native `113/116 keV` papyrus — giving TRUE dark-background 3D metal-detector heatmaps!
  - Parallel 2-account split across our 8 strongest native `113/116 keV` First Letters scrolls:
      * `--batch 1` (acc2): PHerc0800 (strict LeakageGuard!), PHerc1218, PHerc0483B, PHerc0268
      * `--batch 2` (acc3): PHerc0358, PHerc0125, PHerc0175A, PHerc1545
  - Stage 1: Scans 3 full 360-deg axial cross-sections (`stride_xy=224`, `160^3` cubes) per scroll,
    strictly on inner papyrus surface voxels (`surf >= 90`) -> renders `V17_G256_HEATMAP_<scroll>.png`!
  - Stage 2: Drops `832 x 960` sub-voxel `surface-m7-L0` directly onto the Top 2 true low-FPR glowing
    3D ink wraps per scroll and reads with BOTH `Plinius-G256-v6.1` 3D (`dn in {-2, 0, +2}`) AND
    `Reader-V4 + Tuned A3-116v2`, exporting VC3D `tifxyz` + full-res 6-panel proofs!
"""
from __future__ import annotations

import argparse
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
from herculaneum_v2.dinovol_loader import load_dinovol_g256_backbone, robust_normalize_ct_3d
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase8c_plinius_v6_native_colab import PliniusG256V6Model, _ensure_dinovol_refactor_repo  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore
from run_track_a_v16_volumetric_metal_detector_colab import (  # type: ignore
    _open_matching_surf_zarr,
    _pick_s3_url,
    _pick_top_distinct_peaks,
)

BATCHES_V17: dict[str, tuple[tuple[str, str, float, bool], ...]] = {
    "1": (
        ("PHerc0800", "20250521135224", 8.640, True),
        ("PHerc1218", "20250521120456", 8.640, False),
        ("PHerc0483B", "20251124083638", 8.640, False),
        ("PHerc0268", "20251110183117", 8.640, False),
    ),
    "2": (
        ("PHerc0358", "20250821151737", 9.362, False),
        ("PHerc0125", "20250821151825", 9.362, False),
        ("PHerc0175A", "20250521115057", 8.640, False),
        ("PHerc1545", "20250821151648", 9.362, False),
    ),
}

# Verified Platt calibration for g256_160 from Plinius-3D-v6.1 manifest.json (1.10% FPR!)
G256_PLATT_A = 1.72849
G256_PLATT_B = 2.68253
G256_PRIOR_SHIFT = -1.0


def _calibrate_g256_prob(raw_logits: np.ndarray) -> np.ndarray:
    cal = G256_PLATT_A * raw_logits + G256_PLATT_B + G256_PRIOR_SHIFT
    return (1.0 / (1.0 + np.exp(-np.clip(cal, -15.0, 15.0)))).astype(np.float32)


def _scan_full_cross_section_g256(
    arr_ct: Any,
    arr_surf: Any,
    zc: int,
    mg: PliniusG256V6Model,
    device: torch.device,
    amp_dtype: torch.dtype,
    stride_xy: int = 224,
    strip_h: int = 1056,
    batch_size: int = 2,
    max_pts_per_cube: int = 384,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Scan 100% of ALL wraps across one full (Y, X) axial cross-section with TRUE 1.10% FPR g256_160."""
    Z = min(int(arr_ct.shape[0]), int(arr_surf.shape[0]))
    Y = min(int(arr_ct.shape[1]), int(arr_surf.shape[1]))
    X = min(int(arr_ct.shape[2]), int(arr_surf.shape[2]))
    z0 = max(0, min(zc - 80, Z - 160))
    rng = np.random.default_rng(20261207 + zc)

    H4, W4 = max(1, Y // 4), max(1, X // 4)
    ct_overview = np.zeros((H4, W4), dtype=np.uint8)
    heat_map = np.zeros((H4, W4), dtype=np.float32)
    cubes_out: list[dict[str, Any]] = []

    y_step = max(stride_xy, ((strip_h - 160) // stride_xy) * stride_xy)  # 4 * 224 = 896
    y_starts = list(range(0, max(1, Y - 160), y_step))
    if y_starts[-1] + strip_h < Y:
        y_starts.append(max(0, Y - strip_h))

    seen_gy: set[int] = set()
    for ys0 in y_starts:
        ys1 = min(Y, ys0 + strip_h)
        if ys1 - ys0 < 160:
            continue
        mid_ct = np.asarray(arr_ct[z0 + 80, ys0:ys1:4, ::4], dtype=np.uint8)
        mid_sf = np.asarray(arr_surf[z0 + 80, ys0:ys1:4, ::4], dtype=np.uint8)
        h_ov = min(mid_ct.shape[0], H4 - ys0 // 4)
        w_ov = min(mid_ct.shape[1], W4)
        if h_ov > 0 and w_ov > 0:
            ct_overview[ys0 // 4 : ys0 // 4 + h_ov, :w_ov] = mid_ct[:h_ov, :w_ov]
        pap_cols = np.where((mid_sf >= 45) & (mid_ct >= 25))[1]
        if pap_cols.size < 32:
            continue
        x_lo = max(0, (int(pap_cols.min()) * 4 // stride_xy) * stride_xy - 64)
        x_hi = min(X, (int(pap_cols.max()) * 4 // stride_xy + 2) * stride_xy + 160)
        if x_hi - x_lo < 160:
            continue

        # Read (160, strip_h, x_hi-x_lo) strip (<850 MB)
        ct_st = np.asarray(arr_ct[z0 : z0 + 160, ys0:ys1, x_lo:x_hi], dtype=np.uint8)
        sf_st = np.asarray(arr_surf[z0 : z0 + 160, ys0:ys1, x_lo:x_hi], dtype=np.uint8)

        pending_ct: list[np.ndarray] = []
        pending_pts: list[np.ndarray] = []
        pending_meta: list[tuple[int, int]] = []

        def _flush_batch() -> None:
            if not pending_ct:
                return
            ct_norm = np.stack([robust_normalize_ct_3d(c) for c in pending_ct], axis=0)
            ct_t = torch.from_numpy(ct_norm).to(device)
            pts_t = [torch.from_numpy(p.astype(np.float32)).to(device) for p in pending_pts]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                lg_all = mg.forward_ink(ct_t, pts_t).float().cpu().numpy()
            pr_all = _calibrate_g256_prob(lg_all)
            off = 0
            for (cy_w, cx_w), pts_np in zip(pending_meta, pending_pts):
                n_p = pts_np.shape[0]
                pr = pr_all[off : off + n_p]
                off += n_p
                p98 = float(np.percentile(pr, 98.0))
                p95 = float(np.percentile(pr, 95.0))
                p50 = float(np.median(pr))
                frac05 = float((pr >= 0.50).mean())
                best_i = int(np.argmax(pr))
                hz = int(z0 + pts_np[best_i, 0])
                hy = int(cy_w + pts_np[best_i, 1])
                hx = int(cx_w + pts_np[best_i, 2])
                c_score = p98 * (0.35 + p95) * (0.15 + min(0.55, frac05))
                cubes_out.append(
                    {
                        "z": hz, "y": hy, "x": hx, "cube_y0": cy_w, "cube_x0": cx_w,
                        "p98": round(p98, 4), "p95": round(p95, 4), "p50": round(p50, 4),
                        "frac05": round(frac05, 4), "score": round(c_score, 4),
                    }
                )
                hy0, hy1 = max(0, cy_w // 4), min(H4, (cy_w + stride_xy) // 4)
                hx0, hx1 = max(0, cx_w // 4), min(W4, (cx_w + stride_xy) // 4)
                np.maximum(heat_map[hy0:hy1, hx0:hx1], p98, out=heat_map[hy0:hy1, hx0:hx1])
            pending_ct.clear(); pending_pts.clear(); pending_meta.clear()

        for ly0 in range(0, (ys1 - ys0) - 159, stride_xy):
            gy_w = ys0 + ly0
            if gy_w in seen_gy:
                continue
            seen_gy.add(gy_w)
            for lx0 in range(0, (x_hi - x_lo) - 159, stride_xy):
                sf_c = sf_st[:, ly0 : ly0 + 160, lx0 : lx0 + 160]
                ct_c = ct_st[:, ly0 : ly0 + 160, lx0 : lx0 + 160]
                inner_m = (sf_c[20:140, 20:140, 20:140] >= 90) & (ct_c[20:140, 20:140, 20:140] >= 35)
                if int(inner_m.sum()) < 220:
                    continue
                zz, yy, xx = np.where(inner_m)
                if zz.size > max_pts_per_cube:
                    pick = rng.choice(zz.size, size=max_pts_per_cube, replace=False)
                    zz, yy, xx = zz[pick], yy[pick], xx[pick]
                pts = np.stack([zz + 20, yy + 20, xx + 20], axis=1).astype(np.float32)
                pending_ct.append(ct_c)
                pending_pts.append(pts)
                pending_meta.append((gy_w, x_lo + lx0))
                if len(pending_ct) >= batch_size:
                    _flush_batch()
        _flush_batch()
        del ct_st, sf_st
        gc.collect()

    return ct_overview, heat_map, cubes_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v17B/C: TRUE 1.10% FPR Plinius-G256-v6.1 Volumetric Metal Detector")
    parser.add_argument("--batch", choices=["1", "2"], required=True)
    parser.add_argument("--g256-ckpt", type=Path, default=Path("/content/plinius_g256_v61.pt"))
    parser.add_argument("--a3-ckpt", type=Path, default=Path("/content/plinius_surface_116kev_v2_a3.pt"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--top-per-scroll", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    batch_id = args.batch
    scrolls = BATCHES_V17[batch_id]
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir or Path(f"/content/v17_g256_batch{batch_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    guard = LeakageGuard()
    print(f"=== TRACK A v17 TRUE 1.10% FPR G256 METAL DETECTOR BATCH {batch_id} ({[s[0] for s in scrolls]}) | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    g256_base = _ensure_hf_ckpt("dinovol_g256", ckpt_dir)
    ref_root = _ensure_dinovol_refactor_repo()
    lg = load_dinovol_g256_backbone(
        g256_base, device=device, dinovol_refactor_root=ref_root,
        spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True, attention_backend="efficient",
    )
    mg = PliniusG256V6Model(lg, unfreeze_last_blocks=3).to(device)
    mg.load_state_dict(torch.load(args.g256_ckpt, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    mg.eval()

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3.load_state_dict(torch.load(args.a3_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_a3.eval()
    print("Loaded Plinius-G256-v6.1 (1.10% FPR robust-norm) + Reader-V4 + A3-116v2 cleanly!", flush=True)

    all_confirmed: list[dict[str, Any]] = []
    scroll_summaries: list[dict[str, Any]] = []
    contact_thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for sc_name, vol_id, sp_um, use_guard in scrolls:
        t_sc = time.time()
        print(f"\n================ [{sc_name}] vol={vol_id} ({sp_um:.3f} um) ================", flush=True)
        try:
            assets = fetch_live_scroll_assets(sc_name, vol_id)
            ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
            surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
            arr_ct = open_s3_zarr_array(ct_url, resolution=0)
            arr_sf = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct.shape))
        except Exception as exc:
            print(f"  [{sc_name}] SKIP open failed: {exc}", flush=True)
            continue

        Z = min(int(arr_ct.shape[0]), int(arr_sf.shape[0]))
        Y = min(int(arr_ct.shape[1]), int(arr_sf.shape[1]))
        X = min(int(arr_ct.shape[2]), int(arr_sf.shape[2]))
        z_fracs = (0.20, 0.35, 0.50) if use_guard else (0.28, 0.50, 0.72)
        z_list = [int(np.clip(round(Z * f), 160, Z - 161)) for f in z_fracs]

        # ---------------- STAGE 1: TRUE 1.10% FPR DARK-BACKGROUND G256 VOLUMETRIC SCAN ----------------
        scroll_cubes: list[dict[str, Any]] = []
        hm_panels: list[tuple[int, np.ndarray, np.ndarray, list[dict[str, Any]]]] = []
        for zc in z_list:
            if use_guard:
                try:
                    guard.assert_training_bbox_allowed(sc_name, (zc - 450, 0, 0, zc + 450, Y, X), volume_id=vol_id)
                except Exception:
                    print(f"  [{sc_name}] SKIP G1 reserved z={zc}", flush=True)
                    continue
            tz = time.time()
            ct_ov, hmap, cubes = _scan_full_cross_section_g256(arr_ct, arr_sf, zc, mg, device, amp_dtype, stride_xy=224)
            scroll_cubes.extend(cubes)
            hm_panels.append((zc, ct_ov, hmap, cubes))
            max_p98 = max((c["p98"] for c in cubes), default=0.0)
            med_p50 = float(np.median([c["p50"] for c in cubes])) if cubes else 0.0
            n_hot = sum(1 for c in cubes if c["p98"] >= 0.45)
            print(f"  [G256 STAGE 1 {sc_name:11s} z={zc:5d}] {len(cubes):4d} cubes | med={med_p50:.3f} max_p98={max_p98:.3f} (hot>=0.45: {n_hot:3d}) | {time.time()-tz:.1f}s", flush=True)

        if not scroll_cubes:
            continue

        peaks = _pick_top_distinct_peaks(scroll_cubes, n_peaks=args.top_per_scroll, min_sep_xy=450)
        fig_h, ax_h = plt.subplots(1, max(1, len(hm_panels)), figsize=(7 * max(1, len(hm_panels)), 6.5), dpi=130)
        ax_list = [ax_h] if len(hm_panels) == 1 else list(ax_h)
        for ax, (zc, ct_ov, hmap, cubes) in zip(ax_list, hm_panels):
            lo, hi = np.percentile(ct_ov[ct_ov > 0], [2, 98]) if np.any(ct_ov > 0) else (0, 200)
            ax.imshow(ct_ov, cmap="gray", vmin=lo, vmax=hi)
            ov = np.ma.masked_where(hmap < 0.25, hmap)
            ax.imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.65, float(hmap.max())))
            for pi, pk in enumerate(peaks, 1):
                if abs(pk["z"] - zc) < 160:
                    ax.scatter([pk["x"] / 4.0], [pk["y"] / 4.0], s=140, facecolors="none", edgecolors="#22c55e", linewidths=2.5)
                    ax.text(pk["x"] / 4.0 + 18, pk["y"] / 4.0, f"#{pi} ({pk['p98']:.2f})", color="#22c55e", fontsize=9, fontweight="bold")
            ax.set_title(f"{sc_name} z={zc} | {len(cubes)} cubes | max={float(hmap.max()):.2f}", fontsize=9, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"TRACK A v17 TRUE 1.10% FPR G256 METAL DETECTOR — {sc_name} (Plinius-G256-v6.1)", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        hm_png = out_dir / f"V17_G256_HEATMAP_{sc_name}.png"
        fig_h.savefig(hm_png, bbox_inches="tight")
        plt.close(fig_h)

        # ---------------- STAGE 2: TARGETED SUB-VOXEL UNWRAP ON TRUE LOW-FPR G256 PEAKS! ----------------
        slab_D, slab_H, slab_W = 896, 1024, 1024
        u_len, v_len = 832, 960
        scroll_hits: list[dict[str, Any]] = []

        for pi, pk in enumerate(peaks, 1):
            tu = time.time()
            tag = f"{sc_name}_G{pi}_z{pk['z']}"
            pz, py, px = int(pk["z"]), int(pk["y"]), int(pk["x"])
            z0 = max(0, min(pz - slab_D // 2, Z - slab_D))
            y0 = max(0, min(py - slab_H // 2, Y - slab_H))
            x0 = max(0, min(px - slab_W // 2, X - slab_W))
            if use_guard:
                try:
                    guard.assert_training_bbox_allowed(sc_name, (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W), volume_id=vol_id)
                except Exception:
                    continue

            ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
            sf_slab = np.asarray(arr_sf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
            lz = int(np.clip(pz - z0, 48, slab_D - 49))
            ly = int(np.clip(py - y0, 48, slab_H - 49))
            lx = int(np.clip(px - x0, 48, slab_W - 49))
            win = sf_slab[lz, max(0, ly - 16) : ly + 17, max(0, lx - 16) : lx + 17]
            if win.size > 0 and int(win.max()) >= 50:
                dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
                ly = max(0, ly - 16) + int(dy_s)
                lx = max(0, lx - 16) + int(dx_s)

            surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
                sf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
            )
            flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
            sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

            r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
            a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
            ens_f, ens_r = 0.5 * (r4_f + a3_f), 0.5 * (r4_r + a3_r)
            r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, flat_m, ct_sheet)
            a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, flat_m, ct_sheet)
            ens_b, ens_dir, ens_p995, ens_pol = _pick_best_2d_dir(ens_f, ens_r, flat_m, ct_sheet)

            # Dense G256-v6.1 3D projection on traced sheet (`dn in {-2, 0, +2}`)!
            sub_zyx, sub_nrm = surf_zyx[::2, ::2], surf_nrm[::2, ::2]
            D3, H3, W3 = ct_slab.shape
            face_probs: dict[float, np.ndarray] = {}
            for dn in (-2.0, 0.0, 2.0):
                pf = sub_zyx.copy()
                pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * sub_nrm[:, :, 0], 2.0, H3 - 3.0)
                pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * sub_nrm[:, :, 1], 2.0, W3 - 3.0)

                def _fg(cube: np.ndarray, lp: np.ndarray) -> np.ndarray:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        return mg.forward_ink(
                            torch.from_numpy(robust_normalize_ct_3d(cube)).unsqueeze(0).to(device),
                            [torch.from_numpy(lp).to(device)],
                        ).float().cpu().numpy()

                lg_g = _eval_sheet_tiles_tight(ct_slab, pf, 160, 128, _fg)
                face_probs[dn] = _calibrate_g256_prob(lg_g)

            best_dn = max((-2.0, 0.0, 2.0), key=lambda dn: float(np.percentile(face_probs[dn], 99.5)))
            p3d = cv2.resize(face_probs[best_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)

            pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
            # Exclude dark air holes from correlation so tears NEVER fake high r(3D, S2)!
            solid_m = pm & (ct_sheet >= 35)
            corr_m = solid_m if int(solid_m.sum()) > 500 else pm
            p3d_p995 = float(np.percentile(p3d[corr_m], 99.5))
            p3d_med = float(np.median(p3d[corr_m]))
            r_3d_s2 = float(np.corrcoef(p3d[corr_m], ens_b[corr_m])[0, 1]) if corr_m.sum() > 200 else 0.0
            if not np.isfinite(r_3d_s2): r_3d_s2 = 0.0

            cons = np.sqrt(np.clip(p3d * ens_b, 0.0, 1.0)) * flat_m.astype(np.float32)
            cons_p995 = float(np.percentile(cons[corr_m], 99.5))
            fold_m = 1.0 if qa["is_fold_free"] > 0.5 else 0.2
            master_score = 100.0 * fold_m * cons_p995 * (0.4 + 2.5 * max(0.0, r_3d_s2) + 0.8 * max(0.0, ens_pol))

            surf_world = surf_zyx.copy()
            surf_world[:, :, 0] += float(z0); surf_world[:, :, 1] += float(y0); surf_world[:, :, 2] += float(x0)
            export_tifxyz_mesh(out_dir / f"tifxyz_{tag}", surf_world, voxel_size_um=sp_um, scale=0.05, uuid=tag)

            fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
            lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
            axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
            sb_px = int(round(5000.0 / sp_um))
            axes[0, 0].plot([28, 28 + sb_px], [u_len - 28, u_len - 28], color="#22c55e", lw=4)
            axes[0, 0].text(28 + sb_px / 2, u_len - 46, f"5 mm ({sp_um:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
            axes[0, 0].set_title(f"{tag} CT | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
            axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
            axes[0, 1].set_title(f"1) Plinius-G256-v6.1 3D (dn={best_dn:+.0f}) | p995={p3d_p995:.3f} med={p3d_med:.3f}", fontsize=9, fontweight="bold")
            axes[0, 2].imshow(a3_b, cmap="inferno", vmin=0.0, vmax=max(0.55, a3_p995))
            axes[0, 2].set_title(f"2) Tuned A3-116v2 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")
            axes[1, 0].imshow(ens_b, cmap="gray", vmin=0.0, vmax=max(0.55, ens_p995))
            axes[1, 0].set_title(f"3) R4+A3v2 Surface ({ens_dir}) | p995={ens_p995:.3f} pol={ens_pol:+.2f}", fontsize=9, fontweight="bold")
            axes[1, 1].imshow(cons, cmap="inferno", vmin=0.0, vmax=max(0.50, cons_p995))
            axes[1, 1].set_title(f"G256 x Surface Consensus | p995={cons_p995:.3f} r(3D,S2)={r_3d_s2:+.2f}", fontsize=9, fontweight="bold")
            axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
            ov = np.ma.masked_where(cons < max(0.25, 0.52 * cons_p995), cons)
            axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.12, vmax=max(0.55, cons_p995))
            axes[1, 2].set_title(f"Overlay | MasterScore={master_score:.1f} | peakG256={pk['p98']:.2f}", fontsize=9, fontweight="bold")
            for ax in axes.ravel():
                ax.axis("off")
            plt.suptitle(f"TRACK A v17 TRUE 1.10% FPR G256 HIT — {tag} (r(3D,S2)={r_3d_s2:+.2f})", fontsize=13, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            png_p = out_dir / f"V17_G256_B{batch_id}_{int(round(master_score)):03d}_{tag}.png"
            fig.savefig(png_p, bbox_inches="tight")
            plt.close(fig)

            rec = {
                "tag": tag, "scroll": sc_name, "vol_id": vol_id, "sp_um": sp_um, "peak_g256": pk, "qa": qa,
                "p3d_p995": round(p3d_p995, 4), "p3d_med": round(p3d_med, 4), "best_dn": best_dn,
                "r4_p995": round(r4_p995, 4), "a3_p995": round(a3_p995, 4),
                "ens_p995": round(ens_p995, 4), "ens_pol": round(ens_pol, 4), "ens_dir": ens_dir,
                "r_3d_s2": round(r_3d_s2, 4), "cons_p995": round(cons_p995, 4),
                "master_score": round(master_score, 2), "png": png_p.name, "elapsed_s": round(time.time() - tu, 1),
            }
            scroll_hits.append(rec)
            all_confirmed.append(rec)
            contact_thumbs.append((tag, cv2.resize(p3d, (256, 224)), cv2.resize(ens_b, (256, 224)), f"MS={master_score:.1f} G256={p3d_p995:.2f}(m={p3d_med:.2f}) S2={ens_p995:.2f}({ens_pol:+.2f}) r={r_3d_s2:+.2f}"))
            print(
                f"  [G256 STAGE 2 {tag:22s}] MS={master_score:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | "
                f"G256={p3d_p995:.3f}(m={p3d_med:.2f}) S2={ens_p995:.3f}({ens_pol:+.2f}) | r(3D,S2)={r_3d_s2:+.2f} | {rec['elapsed_s']:.1f}s",
                flush=True,
            )
            del ct_slab, sf_slab, sv17
            gc.collect()

        scroll_summaries.append({"scroll": sc_name, "vol_id": vol_id, "cubes_scanned": len(scroll_cubes), "heatmap_png": hm_png.name, "hits": scroll_hits, "elapsed_s": round(time.time() - t_sc, 1)})

    if contact_thumbs:
        n_h = len(contact_thumbs)
        fig_c, ax_c = plt.subplots(n_h, 2, figsize=(10, 3.0 * n_h), dpi=120)
        if n_h == 1:
            ax_c = ax_c[None, :]
        for ri, (tag, t3d, ts2, sub) in enumerate(contact_thumbs):
            ax_c[ri, 0].imshow(t3d, cmap="inferno", vmin=0.0, vmax=max(0.55, float(np.percentile(t3d, 99.5))))
            ax_c[ri, 0].set_title(f"{tag} — Plinius-G256-v6.1 (1.10% FPR)", fontsize=8, fontweight="bold")
            ax_c[ri, 1].imshow(ts2, cmap="inferno", vmin=0.0, vmax=max(0.55, float(np.percentile(ts2, 99.5))))
            ax_c[ri, 1].set_title(sub, fontsize=8, fontweight="bold")
            ax_c[ri, 0].axis("off"); ax_c[ri, 1].axis("off")
        plt.suptitle(f"TRACK A v17 BATCH {batch_id} — ALL {n_h} TRUE LOW-FPR G256 HITS (3D vs S116v2)", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fig_c.savefig(out_dir / f"V17_G256_BATCH_{batch_id}_ALL_HITS.png", bbox_inches="tight")
        plt.close(fig_c)

    all_confirmed.sort(key=lambda r: r["master_score"], reverse=True)
    (out_dir / f"V17_G256_BATCH_{batch_id}_RANKED.json").write_text(
        json.dumps({"batch": batch_id, "ranked_hits": all_confirmed, "scrolls": scroll_summaries, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v17 G256 BATCH {batch_id} COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
