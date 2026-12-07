"""Track A v16 — $250,000 First Letters Prize:
Full-Cross-Section `Plinius-3D-v6.1` Volumetric Metal Detector -> Targeted `Plinius-Surface-116keV-v2` Unwrapping
Across ALL 17 Official `first-letters-2027` Scrolls (+ `PHerc1203` 2.403 um / 77 keV Scan)!

Solves the needle-in-a-haystack coverage limit exposed in v12-v15:
  - Sampling 2 random wraps/Z covers only ~0.15% of a scroll's ~100 wraps (~2,000 cm^2).
  - None of the 17 First Letters scrolls have public `ink-3d` maps (`ink3d = 0` on S3).
  - v16 turns our Track B native 113/116 keV `Plinius-Dino-v6` (`plinius_dino_9p6um_v6.pt`, 26 MB)
    into a fast 100%-wrap-coverage 3D Volumetric Metal Detector:
      * Stage 1 (~2-3 min/scroll): Scans 3 full 360-deg axial cross-sections (`z = 28%, 50%, 72%` of Z,
        strictly `LeakageGuard`-checked on PHerc0800!) across 100% of all wraps in low-RAM horizontal
        strips (`128 x 1024 x W`), scoring every papyrus-bearing `128^3` cube on a `192 px` grid
        strictly on `surf >= 90` papyrus voxels! Renders `V16_HEATMAP_<scroll>.png` for every scroll!
      * Stage 2 (~3 min/scroll): Automatically drops sub-voxel `surface-m7-L0` (`832 x 960` px =
        ~0.65 cm^2) DIRECTLY onto the Top 2 hottest 3D ink wrap peaks per scroll and reads them with
        BOTH `Plinius-Dino-v6` 3D (recto autofocus `dn in {-2, 0, +2}`) AND `Reader-V4 + A3-116v2`
        (`Plinius-Surface-116keV-v2`), exporting VC3D `tifxyz` + full-res 6-panel proofs + `r(3D, S116v2)`!

Parallel 3-account split covering ALL 17 First Letters scrolls + PHerc1203 2.4 um:
  - `--batch A` (acc1): PHerc1203_2p4um, PHerc1203, PHerc0483A, PHerc0483B, PHerc0268, PHerc0800 (G1 guard!)
  - `--batch B` (acc2): PHerc0125, PHerc0191, PHerc0257, PHerc0358, PHerc0813, PHerc0826
  - `--batch C` (acc3): PHerc1218, PHerc1545, PHerc0175A, PHerc0175B, PHerc0490A, PHerc0490B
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
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore


# (label, scroll_name, vol_id, native_sp_um, scan_res_level, unwrap_res_level, use_g1_guard)
BATCHES_V16: dict[str, tuple[tuple[str, str, str, float, int, int, bool], ...]] = {
    "A": (
        ("PHerc1203_2p4um", "PHerc1203", "20260319130212", 2.403, 2, 1, False),
        ("PHerc1203", "PHerc1203", "20250820131727", 9.362, 0, 0, False),
        ("PHerc0483A", "PHerc0483A", "20250521140913", 8.640, 0, 0, False),
        ("PHerc0483B", "PHerc0483B", "20251124083638", 8.640, 0, 0, False),
        ("PHerc0268", "PHerc0268", "20251110183117", 8.640, 0, 0, False),
        ("PHerc0800", "PHerc0800", "20250521135224", 8.640, 0, 0, True),
    ),
    "B": (
        ("PHerc0125", "PHerc0125", "20250821151825", 9.362, 0, 0, False),
        ("PHerc0191", "PHerc0191", "20250821151635", 9.362, 0, 0, False),
        ("PHerc0257", "PHerc0257", "20250821151750", 9.362, 0, 0, False),
        ("PHerc0358", "PHerc0358", "20250821151737", 9.362, 0, 0, False),
        ("PHerc0813", "PHerc0813", "20250821151723", 9.362, 0, 0, False),
        ("PHerc0826", "PHerc0826", "20250821151701", 9.362, 0, 0, False),
    ),
    "C": (
        ("PHerc1218", "PHerc1218", "20250521120456", 8.640, 0, 0, False),
        ("PHerc1545", "PHerc1545", "20250821151648", 9.362, 0, 0, False),
        ("PHerc0175A", "PHerc0175A", "20250521115057", 8.640, 0, 0, False),
        ("PHerc0175B", "PHerc0175B", "20250521125822", 8.640, 0, 0, False),
        ("PHerc0490A", "PHerc0490A", "20250521151210", 8.640, 0, 0, False),
        ("PHerc0490B", "PHerc0490B", "20250521151215", 8.640, 0, 0, False),
    ),
}

# Verified Platt calibration for dino_128 from Plinius-3D-v6.1 manifest.json
DINO_PLATT_A = 0.63027
DINO_PLATT_B = 2.09007
DINO_PRIOR_SHIFT = -1.0


def _pick_s3_url(urls: list[str]) -> str:
    for u in urls:
        if "samples/" not in u:
            return u.rstrip("/")
    return urls[0].rstrip("/")


def _calibrate_dino_prob(raw_logits: np.ndarray) -> np.ndarray:
    cal = DINO_PLATT_A * raw_logits + DINO_PLATT_B + DINO_PRIOR_SHIFT
    return (1.0 / (1.0 + np.exp(-np.clip(cal, -15.0, 15.0)))).astype(np.float32)


def _open_matching_surf_zarr(surf_url: str, target_shape: tuple[int, int, int]) -> Any:
    """Open whichever resolution level (0..3) of `surf_url` best matches `target_shape`."""
    best_arr = None
    best_err = 1e18
    tz, ty, tx = target_shape
    for res in (0, 1, 2, 3):
        try:
            a = open_s3_zarr_array(surf_url, resolution=res)
            az, ay, ax = (int(v) for v in a.shape)
            err = abs(az - tz) / max(1.0, tz) + abs(ay - ty) / max(1.0, ty) + abs(ax - tx) / max(1.0, tx)
            if err < best_err:
                best_err = err
                best_arr = a
        except Exception:
            continue
    if best_arr is None:
        raise RuntimeError(f"Could not open any resolution of {surf_url}")
    return best_arr


def _scan_full_cross_section_3d(
    arr_ct: Any,
    arr_surf: Any,
    zc: int,
    md: PliniusDino9p6V2Model,
    device: torch.device,
    amp_dtype: torch.dtype,
    stride_xy: int = 192,
    strip_h: int = 1088,
    batch_size: int = 4,
    max_pts_per_cube: int = 384,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Scan 100% of ALL wraps across one full (Y, X) axial cross-section at `zc` in low-RAM strips."""
    Z = min(int(arr_ct.shape[0]), int(arr_surf.shape[0]))
    Y = min(int(arr_ct.shape[1]), int(arr_surf.shape[1]))
    X = min(int(arr_ct.shape[2]), int(arr_surf.shape[2]))
    z0 = max(0, min(zc - 64, Z - 128))
    rng = np.random.default_rng(20261207 + zc)

    # Build coarse 4x axial overview CT + 3D ink probability map!
    H4, W4 = max(1, Y // 4), max(1, X // 4)
    ct_overview = np.zeros((H4, W4), dtype=np.uint8)
    heat_map = np.zeros((H4, W4), dtype=np.float32)
    cubes_out: list[dict[str, Any]] = []

    y_step = max(stride_xy, ((strip_h - 128) // stride_xy) * stride_xy)  # exact multiple of 192 (=960)!
    y_starts = list(range(0, max(1, Y - 128), y_step))
    if y_starts[-1] + strip_h < Y:
        y_starts.append(max(0, Y - strip_h))

    seen_gy: set[int] = set()
    for ys0 in y_starts:
        ys1 = min(Y, ys0 + strip_h)
        if ys1 - ys0 < 128:
            continue
        # Quick coarse check on middle slice of strip to skip pure-black empty borders!
        mid_ct = np.asarray(arr_ct[z0 + 64, ys0:ys1:4, ::4], dtype=np.uint8)
        mid_sf = np.asarray(arr_surf[z0 + 64, ys0:ys1:4, ::4], dtype=np.uint8)
        h_ov = min(mid_ct.shape[0], H4 - ys0 // 4)
        w_ov = min(mid_ct.shape[1], W4)
        if h_ov > 0 and w_ov > 0:
            ct_overview[ys0 // 4 : ys0 // 4 + h_ov, :w_ov] = mid_ct[:h_ov, :w_ov]
        pap_cols = np.where((mid_sf >= 45) & (mid_ct >= 25))[1]
        if pap_cols.size < 32:
            continue
        x_lo = max(0, (int(pap_cols.min()) * 4 // stride_xy) * stride_xy - 64)
        x_hi = min(X, (int(pap_cols.max()) * 4 // stride_xy + 2) * stride_xy + 128)
        if x_hi - x_lo < 128:
            continue

        # Read full (128, strip_h, x_hi-x_lo) CT & Surface strip in one clean Zarr read (<650 MB)!
        ct_st = np.asarray(arr_ct[z0 : z0 + 128, ys0:ys1, x_lo:x_hi], dtype=np.uint8)
        sf_st = np.asarray(arr_surf[z0 : z0 + 128, ys0:ys1, x_lo:x_hi], dtype=np.uint8)

        # Enumerate all papyrus-bearing 128^3 cubes in this strip
        pending_ct: list[np.ndarray] = []
        pending_pts: list[np.ndarray] = []
        pending_meta: list[tuple[int, int]] = []

        def _flush_batch() -> None:
            if not pending_ct:
                return
            ct_t = torch.from_numpy(np.stack(pending_ct, axis=0).astype(np.float32) / 255.0).to(device)
            pts_t = [torch.from_numpy(p.astype(np.float32)).to(device) for p in pending_pts]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                lg_all = md.forward_ink(ct_t, pts_t).float().cpu().numpy()
            pr_all = _calibrate_dino_prob(lg_all)
            off = 0
            for (cy_w, cx_w), pts_np in zip(pending_meta, pending_pts):
                n_p = pts_np.shape[0]
                pr = pr_all[off : off + n_p]
                off += n_p
                p98 = float(np.percentile(pr, 98.0))
                p95 = float(np.percentile(pr, 95.0))
                p90 = float(np.percentile(pr, 90.0))
                frac05 = float((pr >= 0.50).mean())
                best_i = int(np.argmax(pr))
                hz = int(z0 + pts_np[best_i, 0])
                hy = int(cy_w + pts_np[best_i, 1])
                hx = int(cx_w + pts_np[best_i, 2])
                c_score = p98 * (0.4 + p95) * (0.20 + min(0.50, frac05))
                cubes_out.append(
                    {
                        "z": hz,
                        "y": hy,
                        "x": hx,
                        "cube_y0": cy_w,
                        "cube_x0": cx_w,
                        "p98": round(p98, 4),
                        "p95": round(p95, 4),
                        "p90": round(p90, 4),
                        "frac05": round(frac05, 4),
                        "score": round(c_score, 4),
                    }
                )
                # Paint onto 4x heatmap
                hy0, hy1 = max(0, cy_w // 4), min(H4, (cy_w + stride_xy) // 4)
                hx0, hx1 = max(0, cx_w // 4), min(W4, (cx_w + stride_xy) // 4)
                np.maximum(heat_map[hy0:hy1, hx0:hx1], p98, out=heat_map[hy0:hy1, hx0:hx1])
            pending_ct.clear()
            pending_pts.clear()
            pending_meta.clear()

        for ly0 in range(0, (ys1 - ys0) - 127, stride_xy):
            gy_w = ys0 + ly0
            if gy_w in seen_gy:
                continue
            seen_gy.add(gy_w)
            for lx0 in range(0, (x_hi - x_lo) - 127, stride_xy):
                sf_c = sf_st[:, ly0 : ly0 + 128, lx0 : lx0 + 128]
                ct_c = ct_st[:, ly0 : ly0 + 128, lx0 : lx0 + 128]
                # Sample papyrus surface voxels strictly inside inner [16:112]^3 core
                inner_m = (sf_c[16:112, 16:112, 16:112] >= 90) & (ct_c[16:112, 16:112, 16:112] >= 35)
                if int(inner_m.sum()) < 200:
                    continue
                zz, yy, xx = np.where(inner_m)
                if zz.size > max_pts_per_cube:
                    pick = rng.choice(zz.size, size=max_pts_per_cube, replace=False)
                    zz, yy, xx = zz[pick], yy[pick], xx[pick]
                pts = np.stack([zz + 16, yy + 16, xx + 16], axis=1).astype(np.float32)
                pending_ct.append(ct_c)
                pending_pts.append(pts)
                pending_meta.append((gy_w, x_lo + lx0))
                if len(pending_ct) >= batch_size:
                    _flush_batch()
        _flush_batch()
        del ct_st, sf_st
        gc.collect()

    return ct_overview, heat_map, cubes_out


def _pick_top_distinct_peaks(cubes: list[dict[str, Any]], n_peaks: int = 2, min_sep_xy: int = 450) -> list[dict[str, Any]]:
    ranked = sorted(cubes, key=lambda c: c["score"], reverse=True)
    picks: list[dict[str, Any]] = []
    for c in ranked:
        if all(abs(c["z"] - p["z"]) >= 600 or ((c["y"] - p["y"]) ** 2 + (c["x"] - p["x"]) ** 2) ** 0.5 >= min_sep_xy for p in picks):
            picks.append(c)
            if len(picks) >= n_peaks:
                break
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v16: Full-Scroll 3D Volumetric Metal Detector -> Targeted Unwrap")
    parser.add_argument("--batch", choices=["A", "B", "C"], required=True)
    parser.add_argument("--dino-ckpt", type=Path, default=Path("/content/plinius_dino_9p6um_v6.pt"))
    parser.add_argument("--a3-ckpt", type=Path, default=Path("/content/plinius_surface_116kev_v2_a3.pt"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--top-per-scroll", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    batch_id = args.batch
    scrolls = BATCHES_V16[batch_id]
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir or Path(f"/content/v16_metal_batch{batch_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    guard = LeakageGuard()
    print(f"=== TRACK A v16 VOLUMETRIC 3D METAL DETECTOR BATCH {batch_id} ({[s[0] for s in scrolls]}) | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    # Load 3D Volumetric Metal Detector (Plinius-Dino-v6!) + Stage 2 Surface Readers (Reader-V4 + Tuned A3-116v2!)
    dino_base = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    ld = load_dinovol_backbone(dino_base, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    md.load_state_dict(torch.load(args.dino_ckpt, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    md.eval()

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3.load_state_dict(torch.load(args.a3_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_a3.eval()
    print("Loaded Plinius-Dino-v6 (3D Metal Detector) + Reader-V4 + A3-116v2 cleanly!", flush=True)

    all_confirmed: list[dict[str, Any]] = []
    scroll_summaries: list[dict[str, Any]] = []
    contact_thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for label, sc_name, vol_id, native_sp, scan_res, unwrap_res, use_guard in scrolls:
        t_sc = time.time()
        print(f"\n================ [{label}] vol={vol_id} (scan_L{scan_res}, unwrap_L{unwrap_res}) ================", flush=True)
        try:
            assets = fetch_live_scroll_assets(sc_name, vol_id)
            ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
            surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
            arr_ct_scan = open_s3_zarr_array(ct_url, resolution=scan_res)
            arr_sf_scan = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_scan.shape))
            arr_ct_unw = arr_ct_scan if unwrap_res == scan_res else open_s3_zarr_array(ct_url, resolution=unwrap_res)
            arr_sf_unw = arr_sf_scan if unwrap_res == scan_res else _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_unw.shape))
            print(f"  Opened ct_scan={arr_ct_scan.shape} sf_scan={arr_sf_scan.shape} | ct_unw={arr_ct_unw.shape} sf_unw={arr_sf_unw.shape}", flush=True)
        except Exception as exc:
            print(f"  [{label}] SKIP open failed: {exc}", flush=True)
            continue

        Zs = min(int(arr_ct_scan.shape[0]), int(arr_sf_scan.shape[0]))
        Ys = min(int(arr_ct_scan.shape[1]), int(arr_sf_scan.shape[1]))
        Xs = min(int(arr_ct_scan.shape[2]), int(arr_sf_scan.shape[2]))
        z_fracs = (0.22, 0.36, 0.50) if use_guard else (0.28, 0.50, 0.72)
        z_list = [int(np.clip(round(Zs * f), 128, Zs - 129)) for f in z_fracs]

        # ---------------- STAGE 1: 100%-WRAP-COVERAGE 3D VOLUMETRIC METAL DETECTOR ----------------
        scroll_cubes: list[dict[str, Any]] = []
        hm_panels: list[tuple[int, np.ndarray, np.ndarray, list[dict[str, Any]]]] = []
        for zc in z_list:
            if use_guard:
                try:
                    guard.assert_training_bbox_allowed(sc_name, (zc - 450, 0, 0, zc + 450, Ys, Xs), volume_id=vol_id)
                except Exception:
                    print(f"  [{label}] SKIP G1 reserved z={zc}", flush=True)
                    continue
            tz = time.time()
            ct_ov, hmap, cubes = _scan_full_cross_section_3d(arr_ct_scan, arr_sf_scan, zc, md, device, amp_dtype, stride_xy=192)
            scroll_cubes.extend(cubes)
            hm_panels.append((zc, ct_ov, hmap, cubes))
            max_p98 = max((c["p98"] for c in cubes), default=0.0)
            n_hot = sum(1 for c in cubes if c["p98"] >= 0.50)
            print(f"  [STAGE 1 {label:15s} z={zc:5d}] scanned {len(cubes):4d} papyrus cubes across ALL wraps | max_p98={max_p98:.3f} (hot>=0.50: {n_hot:3d}) | {time.time()-tz:.1f}s", flush=True)

        if not scroll_cubes:
            continue

        peaks = _pick_top_distinct_peaks(scroll_cubes, n_peaks=args.top_per_scroll, min_sep_xy=450)
        # Render Full-Scroll 360-deg Axial Metal-Detector Heatmap!
        fig_h, ax_h = plt.subplots(1, max(1, len(hm_panels)), figsize=(7 * max(1, len(hm_panels)), 6.5), dpi=130)
        ax_list = [ax_h] if len(hm_panels) == 1 else list(ax_h)
        for ax, (zc, ct_ov, hmap, cubes) in zip(ax_list, hm_panels):
            lo, hi = np.percentile(ct_ov[ct_ov > 0], [2, 98]) if np.any(ct_ov > 0) else (0, 200)
            ax.imshow(ct_ov, cmap="gray", vmin=lo, vmax=hi)
            ov = np.ma.masked_where(hmap < 0.28, hmap)
            ax.imshow(ov, cmap="inferno", alpha=0.72, vmin=0.20, vmax=max(0.65, float(hmap.max())))
            for pi, pk in enumerate(peaks, 1):
                if abs(pk["z"] - zc) < 128:
                    ax.scatter([pk["x"] / 4.0], [pk["y"] / 4.0], s=140, facecolors="none", edgecolors="#22c55e", linewidths=2.5)
                    ax.text(pk["x"] / 4.0 + 18, pk["y"] / 4.0, f"#{pi} ({pk['p98']:.2f})", color="#22c55e", fontsize=9, fontweight="bold")
            ax.set_title(f"{label} z={zc} | {len(cubes)} cubes | max={float(hmap.max()):.2f}", fontsize=9, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"TRACK A v16 3D VOLUMETRIC METAL DETECTOR (100% WRAPS) — {label} (Plinius-Dino-v6)", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        hm_png = out_dir / f"V16_HEATMAP_{label}.png"
        fig_h.savefig(hm_png, bbox_inches="tight")
        plt.close(fig_h)

        # ---------------- STAGE 2: TARGETED SUB-VOXEL UNWRAP ON TOP GLOWING 3D WRAPS! ----------------
        scale_unw = 2 ** (scan_res - unwrap_res)  # 1 for normal 9um scrolls; 2 for PHerc1203_2p4um (L2->L1)!
        sp_unw = native_sp * (2 ** unwrap_res)
        Zu = min(int(arr_ct_unw.shape[0]), int(arr_sf_unw.shape[0]))
        Yu = min(int(arr_ct_unw.shape[1]), int(arr_sf_unw.shape[1]))
        Xu = min(int(arr_ct_unw.shape[2]), int(arr_sf_unw.shape[2]))
        slab_D, slab_H, slab_W = 896, 1024, 1024
        u_len, v_len = 832, 960

        scroll_hits: list[dict[str, Any]] = []
        for pi, pk in enumerate(peaks, 1):
            tu = time.time()
            tag = f"{label}_P{pi}_z{pk['z']}"
            pz, py, px = int(pk["z"] * scale_unw), int(pk["y"] * scale_unw), int(pk["x"] * scale_unw)
            z0 = max(0, min(pz - slab_D // 2, Zu - slab_D))
            y0 = max(0, min(py - slab_H // 2, Yu - slab_H))
            x0 = max(0, min(px - slab_W // 2, Xu - slab_W))
            if use_guard:
                try:
                    guard.assert_training_bbox_allowed(sc_name, (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W), volume_id=vol_id)
                except Exception:
                    continue

            ct_slab = np.asarray(arr_ct_unw[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
            sf_slab = np.asarray(arr_sf_unw[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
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

            # 2.5D Surface Read (Reader-V4 + Tuned A3-116v2 = ~0.72 AP Native Ensemble!)
            r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
            a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
            ens_f, ens_r = 0.5 * (r4_f + a3_f), 0.5 * (r4_r + a3_r)
            r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, flat_m, ct_sheet)
            a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, flat_m, ct_sheet)
            ens_b, ens_dir, ens_p995, ens_pol = _pick_best_2d_dir(ens_f, ens_r, flat_m, ct_sheet)

            # Dense 3D Plinius-Dino-v6 Projection on the exact traced sheet! (stride-2 for fast 25s read!)
            # If unwrap_res != scan_res (PHerc1203_2p4um L1), downsample slab 2x for 9.6um dino_128!
            if scale_unw == 2:
                ct_3d = ct_slab[::2, ::2, ::2]
                sub_zyx = surf_zyx[::2, ::2] / 2.0
                sub_nrm = surf_nrm[::2, ::2]
            else:
                ct_3d = ct_slab
                sub_zyx = surf_zyx[::2, ::2]
                sub_nrm = surf_nrm[::2, ::2]
            D3, H3, W3 = ct_3d.shape
            face_probs: dict[float, np.ndarray] = {}
            for dn in (-2.0, 0.0, 2.0):
                pf = sub_zyx.copy()
                pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * sub_nrm[:, :, 0], 2.0, H3 - 3.0)
                pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * sub_nrm[:, :, 1], 2.0, W3 - 3.0)

                def _fd(cube: np.ndarray, lp: np.ndarray) -> np.ndarray:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        return md.forward_ink(
                            torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device),
                            [torch.from_numpy(lp).to(device)],
                        ).float().cpu().numpy()

                lg_d = _eval_sheet_tiles_tight(ct_3d, pf, 128, 104, _fd)
                face_probs[dn] = _calibrate_dino_prob(lg_d)

            best_dn = max((-2.0, 0.0, 2.0), key=lambda dn: float(np.percentile(face_probs[dn], 99.5)))
            p3d = cv2.resize(face_probs[best_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)

            pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
            p3d_p995 = float(np.percentile(p3d[pm], 99.5))
            p3d_med = float(np.median(p3d[pm]))
            r_3d_s2 = float(np.corrcoef(p3d[pm], ens_b[pm])[0, 1]) if pm.sum() > 100 else 0.0
            r_ra = float(np.corrcoef(r4_b[pm], a3_b[pm])[0, 1]) if pm.sum() > 100 else 0.0
            if not np.isfinite(r_3d_s2): r_3d_s2 = 0.0
            if not np.isfinite(r_ra): r_ra = 0.0

            cons = np.sqrt(np.clip(p3d * ens_b, 0.0, 1.0)) * flat_m.astype(np.float32)
            cons_p995 = float(np.percentile(cons[pm], 99.5))
            fold_m = 1.0 if qa["is_fold_free"] > 0.5 else 0.2
            master_score = 100.0 * fold_m * cons_p995 * (0.4 + 2.5 * max(0.0, r_3d_s2) + 0.8 * max(0.0, ens_pol))

            surf_world = surf_zyx.copy()
            surf_world[:, :, 0] += float(z0); surf_world[:, :, 1] += float(y0); surf_world[:, :, 2] += float(x0)
            export_tifxyz_mesh(out_dir / f"tifxyz_{tag}", surf_world, voxel_size_um=sp_unw, scale=0.05, uuid=tag)

            fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
            lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
            axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
            sb_px = int(round(5000.0 / sp_unw))
            axes[0, 0].plot([28, 28 + sb_px], [u_len - 28, u_len - 28], color="#22c55e", lw=4)
            axes[0, 0].text(28 + sb_px / 2, u_len - 46, f"5 mm ({sp_unw:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
            axes[0, 0].set_title(f"{tag} CT | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
            axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
            axes[0, 1].set_title(f"1) Plinius-Dino-v6 3D (dn={best_dn:+.0f}) | p995={p3d_p995:.3f} med={p3d_med:.2f}", fontsize=9, fontweight="bold")
            axes[0, 2].imshow(a3_b, cmap="inferno", vmin=0.0, vmax=max(0.55, a3_p995))
            axes[0, 2].set_title(f"2) Tuned A3-116v2 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")
            axes[1, 0].imshow(ens_b, cmap="gray", vmin=0.0, vmax=max(0.55, ens_p995))
            axes[1, 0].set_title(f"3) R4+A3v2 Surface ({ens_dir}) | p995={ens_p995:.3f} pol={ens_pol:+.2f}", fontsize=9, fontweight="bold")
            axes[1, 1].imshow(cons, cmap="inferno", vmin=0.0, vmax=max(0.50, cons_p995))
            axes[1, 1].set_title(f"3D x Surface Consensus | p995={cons_p995:.3f} r(3D,S2)={r_3d_s2:+.2f}", fontsize=9, fontweight="bold")
            axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
            ov = np.ma.masked_where(cons < max(0.28, 0.52 * cons_p995), cons)
            axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, cons_p995))
            axes[1, 2].set_title(f"Overlay | MasterScore={master_score:.1f} | peak3D={pk['p98']:.2f}", fontsize=9, fontweight="bold")
            for ax in axes.ravel():
                ax.axis("off")
            plt.suptitle(f"TRACK A v16 VOLUMETRIC METAL DETECTOR HIT — {tag} (r(3D,S2)={r_3d_s2:+.2f})", fontsize=13, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            png_p = out_dir / f"V16_B{batch_id}_{int(round(master_score)):03d}_{tag}.png"
            fig.savefig(png_p, bbox_inches="tight")
            plt.close(fig)

            rec = {
                "tag": tag,
                "scroll": label,
                "vol_id": vol_id,
                "sp_um": sp_unw,
                "peak_3d": pk,
                "qa": qa,
                "p3d_p995": round(p3d_p995, 4),
                "p3d_med": round(p3d_med, 4),
                "best_dn": best_dn,
                "r4_p995": round(r4_p995, 4),
                "a3_p995": round(a3_p995, 4),
                "ens_p995": round(ens_p995, 4),
                "ens_pol": round(ens_pol, 4),
                "ens_dir": ens_dir,
                "r_3d_s2": round(r_3d_s2, 4),
                "r_r4_a3": round(r_ra, 4),
                "cons_p995": round(cons_p995, 4),
                "master_score": round(master_score, 2),
                "png": png_p.name,
                "elapsed_s": round(time.time() - tu, 1),
            }
            scroll_hits.append(rec)
            all_confirmed.append(rec)
            contact_thumbs.append((tag, cv2.resize(p3d, (256, 224)), cv2.resize(ens_b, (256, 224)), f"MS={master_score:.1f} 3D={p3d_p995:.2f} S2={ens_p995:.2f}({ens_pol:+.2f}) r={r_3d_s2:+.2f}"))
            print(
                f"  [STAGE 2 {tag:22s}] MS={master_score:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | "
                f"3D={p3d_p995:.3f}(m={p3d_med:.2f}) S2={ens_p995:.3f}({ens_pol:+.2f}) | r(3D,S2)={r_3d_s2:+.2f} | {rec['elapsed_s']:.1f}s",
                flush=True,
            )
            del ct_slab, sf_slab, sv17
            gc.collect()

        scroll_summaries.append({"scroll": label, "vol_id": vol_id, "cubes_scanned": len(scroll_cubes), "heatmap_png": hm_png.name, "hits": scroll_hits, "elapsed_s": round(time.time() - t_sc, 1)})

    # Render Batch Master Contact Sheet (All Targeted Hits: 3D vs S116v2 side-by-side!)
    if contact_thumbs:
        n_h = len(contact_thumbs)
        fig_c, ax_c = plt.subplots(n_h, 2, figsize=(10, 3.0 * n_h), dpi=120)
        if n_h == 1:
            ax_c = ax_c[None, :]
        for ri, (tag, t3d, ts2, sub) in enumerate(contact_thumbs):
            ax_c[ri, 0].imshow(t3d, cmap="inferno", vmin=0.0, vmax=max(0.55, float(np.percentile(t3d, 99.5))))
            ax_c[ri, 0].set_title(f"{tag} — Plinius-Dino-v6 3D", fontsize=8, fontweight="bold")
            ax_c[ri, 1].imshow(ts2, cmap="inferno", vmin=0.0, vmax=max(0.55, float(np.percentile(ts2, 99.5))))
            ax_c[ri, 1].set_title(sub, fontsize=8, fontweight="bold")
            ax_c[ri, 0].axis("off"); ax_c[ri, 1].axis("off")
        plt.suptitle(f"TRACK A v16 BATCH {batch_id} — ALL {n_h} VOLUMETRIC METAL-DETECTOR HITS (3D vs S116v2)", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fig_c.savefig(out_dir / f"V16_BATCH_{batch_id}_ALL_HITS.png", bbox_inches="tight")
        plt.close(fig_c)

    all_confirmed.sort(key=lambda r: r["master_score"], reverse=True)
    (out_dir / f"V16_BATCH_{batch_id}_RANKED.json").write_text(
        json.dumps({"batch": batch_id, "ranked_hits": all_confirmed, "scrolls": scroll_summaries, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v16 BATCH {batch_id} COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
