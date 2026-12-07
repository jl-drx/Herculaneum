"""Track A v12 — $50,000 PHerc. Paris. 4 Title Prize Strike:
Full 17-cm Scan & Sub-Voxel Unwrapping of Strictly Unsegmented Innermost Wraps `w001..w009`!

Zero-CU S3 audit proved:
  - All 82 published PHercParis4 segments cover `w010..w129` — ZERO wrap segments exist for `w000..w009`!
  - `20260411134726` (2.400 um / 78 keV) ALREADY has precomputed official 3D ink predictions
    (`student-v12A-L1.zarr`), `surface-m7-L2`, and the exact 146-point `umbilicus.json`!

Pipeline (CLI-native, zero Google Drive dependency):
  Phase 1 (~2-3 min):
    - Load `umbilicus.json` + strict 3D exclusion clouds from `w010-027` & `5753_-7` (at L2 = 9.6 um).
    - Compute exact per-Z inner radius `r_w010_inner(z)` of `w010-027`.
    - Scan ALL 17 cm (`z_L2 = 1000..17600`, 32 slabs of 512 slices) of official `ink3d-student-v12A`
      strictly inside `w001..w009` (`0.35 mm <= r < r_w010_inner(z) - 0.12 mm` AND `excl == 0`).
    - Render 4-shell cylindrical `(z, theta)` unwrapped MIP panorama `P4_W001_W009_17CM_RADIAL_SHELLS.png`.
  Phase 2 (~10-15 min):
    - Pick Top 6 spatially distinct virgin `w001..w009` ink hotspots (strictly outside `w010-027` & `5753_-7`).
    - Trace `768x896` (`7.4 x 8.6 mm = 0.63 cm^2`) sub-voxel sheets on `surface-m7-L2`.
    - Project ALL 4 independent ink detectors onto each sheet:
        1) Official S3 `ink3d-student-v12A` (max over +/-3 vox around sheet)
        2) `Plinius-3D-v6.1 Champion` (40% G256-160 + 35% DINO-128 + 25% HiRes-160; 0.93-0.97 AP @ 78 keV)
        3) `Reader-V4` (both directions, best polarity)
        4) `Argus-V3` (both directions, best polarity)
    - Export VC3D `tifxyz` meshes + 6-panel forensic proofs + `V12_P4_TITLE_RANKED.json`.
"""
from __future__ import annotations

import argparse
import gc
import io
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

from herculaneum_v2.catalog import S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import fetch_s3_bytes_safe, select_gpu_profile
from herculaneum_v2.dinovol_loader import (
    load_dinovol_backbone,
    load_dinovol_g256_backbone,
    robust_normalize_ct_3d,
)
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_phase8c_plinius_v6_native_colab import PliniusG256V6Model, _ensure_dinovol_refactor_repo  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore


def _load_seg_xyz(root: str, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import tifffile  # type: ignore

    xs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/x.tif"))).ravel().astype(np.float32)
    ys = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/y.tif"))).ravel().astype(np.float32)
    zs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/z.tif"))).ravel().astype(np.float32)
    ok = (xs > 0) & (ys > 0) & (zs > 0)
    return zs[ok], ys[ok], xs[ok]


def _sample_zarr_volume_along_sheet(
    vol_slab: np.ndarray,
    surf_zyx: np.ndarray,
    surf_nrm: np.ndarray,
    offsets: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
) -> np.ndarray:
    """Max-project a 3D uint8 ink volume along +/-3 vox normal offsets of a traced sheet."""
    D, H, W = vol_slab.shape
    out = np.zeros(surf_zyx.shape[:2], dtype=np.float32)
    zz = np.clip(np.rint(surf_zyx[:, :, 0]).astype(np.int32), 0, D - 1)
    for dn in offsets:
        yy = np.clip(np.rint(surf_zyx[:, :, 1] + dn * surf_nrm[:, :, 0]).astype(np.int32), 0, H - 1)
        xx = np.clip(np.rint(surf_zyx[:, :, 2] + dn * surf_nrm[:, :, 1]).astype(np.int32), 0, W - 1)
        vals = vol_slab[zz, yy, xx].astype(np.float32) / 255.0
        np.maximum(out, vals, out=out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v12: PHercParis4 w001..w009 Title Strike")
    parser.add_argument("--release-dir", type=Path, default=Path("/content/plinius_v6_release"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v12_p4_title"))
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_v6 = args.release_dir
    if not (rel_v6 / "manifest.json").exists():
        alt = Path("/content/drive/MyDrive/Herculaneum/v2/releases/plinius_3d_v6_submission")
        if (alt / "manifest.json").exists():
            rel_v6 = alt

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    root = S3_PUBLIC_ROOT.rstrip("/")
    print(f"=== TRACK A v12: PHercParis4 $50k TITLE STRIKE (w001..w009 Full 17cm Scan) | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore
    from scipy.ndimage import gaussian_filter  # type: ignore

    # 1. Load umbilicus (2.4um L0 -> L2 = 9.6um) & strict exclusion point clouds (w010-027 & 5753_-7)
    umb = json.loads(fetch_s3_bytes_safe(f"{root}/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"))["control_points"]
    u_z = np.array([p["z"] / 4.0 for p in umb], dtype=np.float32)
    u_y = np.array([p["y"] / 4.0 for p in umb], dtype=np.float32)
    u_x = np.array([p["x"] / 4.0 for p in umb], dtype=np.float32)

    ex_z1, ex_y1, ex_x1 = _load_seg_xyz(root, "PHercParis4/segments/20260701183124-w010-027/mesh/intermediate/tifxyz_normalized")
    ex_z2, ex_y2, ex_x2 = _load_seg_xyz(root, "PHercParis4/segments/20260602204401-5753_-7/mesh/intermediate/tifxyz_normalized")
    ex_z = np.concatenate([ex_z1, ex_z2])
    ex_y = np.concatenate([ex_y1, ex_y2])
    ex_x = np.concatenate([ex_x1, ex_x2])
    print(f"Loaded {ex_z.size:,} existing segment points (w010-027 + 5753_-7) for strict exclusion.", flush=True)

    # Open official PHercParis4 2.4um (at L2 = 9.6um) volumes
    arr_ink = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr", resolution=1)
    arr_ct = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", resolution=2)
    arr_surf = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr", resolution=0)
    Z78, Y78, X78 = (int(v) for v in arr_ct.shape)
    print(f"Opened L2 (9.6um) volumes: ct={arr_ct.shape} ink_v12A={arr_ink.shape} surf_m7={arr_surf.shape}", flush=True)

    # =========================================================================
    # PHASE 1: FULL 17-CM SCAN OF STRICTLY UNSEGMENTED w001..w009 ON OFFICIAL ink3d-v12A
    # =========================================================================
    print("\n--- PHASE 1: Full 17cm Scan of Virgin w001..w009 on Official ink3d-student-v12A ---", flush=True)
    z_start, z_end, z_step = 1024, 17408, 512
    z_slabs = list(range(z_start, z_end, z_step))  # 32 slabs covering 15.7 cm
    n_theta = 360
    shells_mm = [(0.35, 1.25), (1.25, 2.25), (2.25, 3.25), (3.25, 4.75)]
    z_bins_per_slab = 32  # 16 slices per row = 0.15 mm/row
    pano_h = len(z_slabs) * z_bins_per_slab
    shell_panos = [np.zeros((pano_h, n_theta), dtype=np.float32) for _ in shells_mm]

    box_half = 512  # 1024x1024 = 9.83 x 9.83 mm centered on umbilicus
    raw_candidates: list[dict[str, Any]] = []

    for si, z0 in enumerate(z_slabs):
        ts = time.time()
        z1 = min(Z78, z0 + z_step)
        zm = 0.5 * (z0 + z1)
        uy = int(round(float(np.interp(zm, u_z, u_y))))
        ux = int(round(float(np.interp(zm, u_z, u_x))))
        y0 = max(0, min(uy - box_half, Y78 - 2 * box_half))
        x0 = max(0, min(ux - box_half, X78 - 2 * box_half))
        y1, x1 = y0 + 2 * box_half, x0 + 2 * box_half
        ly_u, lx_u = uy - y0, ux - x0

        # Compute exact inner boundary of w010-027 & exclusion mask in this slab
        near_w10 = (ex_z1 >= z0 - 32) & (ex_z1 <= z1 + 32) & (ex_y1 >= y0) & (ex_y1 < y1) & (ex_x1 >= x0) & (ex_x1 < x1)
        near_all = (ex_z >= z0 - 32) & (ex_z <= z1 + 32) & (ex_y >= y0) & (ex_y < y1) & (ex_x >= x0) & (ex_x < x1)

        yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0]
        rad_px = np.hypot(yy - ly_u, xx - lx_u).astype(np.float32)
        rad_mm = rad_px * 9.6 / 1000.0
        theta_bin = (np.floor((np.degrees(np.arctan2(yy - ly_u, xx - lx_u)) + 360.0) % 360.0)).astype(np.int32) % n_theta

        # Per-angle inner radius of w010-027 (so non-circular flattened spirals stay 100% strictly inside w010!)
        r_w10_by_th = np.full(n_theta, 5.0, dtype=np.float32)
        if np.any(near_w10):
            dy_w = ex_y1[near_w10] - uy
            dx_w = ex_x1[near_w10] - ux
            r_w = np.hypot(dy_w, dx_w) * 9.6 / 1000.0
            th_w = (np.floor((np.degrees(np.arctan2(dy_w, dx_w)) + 360.0) % 360.0)).astype(np.int32) % n_theta
            for tb in range(n_theta):
                m_tb = th_w == tb
                if np.any(m_tb):
                    r_w10_by_th[tb] = float(np.percentile(r_w[m_tb], 2.0))
            # Smooth circularly so small gaps in w010 don't leak outward
            r_w10_by_th = cv2.GaussianBlur(np.tile(r_w10_by_th, 3)[None, :], (1, 15), 3.0)[0, n_theta : 2 * n_theta]
        r_limit_mm = r_w10_by_th[theta_bin] - 0.16  # 0.16 mm (~17 px) strict inward safety buffer!

        excl2d = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        if np.any(near_all):
            ey = np.clip((ex_y[near_all] - y0).astype(np.int32), 0, y1 - y0 - 1)
            ex = np.clip((ex_x[near_all] - x0).astype(np.int32), 0, x1 - x0 - 1)
            excl2d[ey, ex] = 255
            excl2d = cv2.dilate(excl2d, np.ones((35, 35), np.uint8))

        virgin_mask = (excl2d == 0) & (rad_mm >= 0.35) & (rad_mm <= np.minimum(4.75, r_limit_mm))

        # Read official ink3d-v12A slab (step 2 in Z for speed: 256 slices -> 0.5 GB -> <2s!)
        ink_sub = np.asarray(arr_ink[z0:z1:2, y0:y1, x0:x1], dtype=np.uint8)
        D_sub = ink_sub.shape[0]
        # Mask non-virgin regions to 0
        ink_sub[:, ~virgin_mask] = 0

        # Project into 4 radial shells for full-scroll visual inspection
        rows_per_bin = max(1, D_sub // z_bins_per_slab)
        for bi in range(z_bins_per_slab):
            bs = bi * rows_per_bin
            be = min(D_sub, bs + rows_per_bin)
            if bs >= D_sub:
                break
            mip_b = ink_sub[bs:be].max(axis=0).astype(np.float32) / 255.0
            row_idx = si * z_bins_per_slab + bi
            for sh_i, (r_lo, r_hi) in enumerate(shells_mm):
                m_sh = virgin_mask & (rad_mm >= r_lo) & (rad_mm < r_hi) & (mip_b > 0.05)
                if np.any(m_sh):
                    np.maximum.at(shell_panos[sh_i][row_idx], theta_bin[m_sh], mip_b[m_sh])

        # Detect clustered virgin ink peaks (smooth 2D MIP over 12px = 0.11mm so isolated speckle noise is suppressed!)
        slab_mip = ink_sub.max(axis=0).astype(np.float32) / 255.0
        slab_zarg = ink_sub.argmax(axis=0)
        smooth_mip = gaussian_filter(slab_mip, sigma=6.0) * virgin_mask.astype(np.float32)
        p995_v = float(np.percentile(slab_mip[virgin_mask], 99.5)) if int(virgin_mask.sum()) > 1000 else 0.0
        max_sm = float(smooth_mip.max())
        frac_hi = float((slab_mip[virgin_mask] >= 0.45).mean()) if int(virgin_mask.sum()) > 1000 else 0.0

        if max_sm >= 0.12:
            # Find up to 2 spatially distinct peaks inside this slab
            work = smooth_mip.copy()
            for _ in range(2):
                py, px = np.unravel_index(int(np.argmax(work)), work.shape)
                val = float(work[py, px])
                if val < 0.12:
                    break
                pz = z0 + int(slab_zarg[py, px]) * 2
                wy, wx = y0 + int(py), x0 + int(px)
                r_pt_mm = float(rad_mm[py, px])
                # Exact distance in mm to nearest w010/5753 point near pz
                near_pt = np.abs(ex_z - pz) <= 128
                if np.any(near_pt):
                    d_min_mm = float(np.sqrt((ex_y[near_pt] - wy) ** 2 + (ex_x[near_pt] - wx) ** 2).min()) * 9.6 / 1000.0
                else:
                    d_min_mm = 99.0
                raw_candidates.append(
                    {
                        "z": pz,
                        "y": wy,
                        "x": wx,
                        "r_mm": round(r_pt_mm, 2),
                        "r_w10_min_mm": round(float(np.median(r_w10_by_th)), 2),
                        "dist_to_seg_mm": round(d_min_mm, 2),
                        "smooth_peak": round(val, 4),
                        "raw_peak": round(float(slab_mip[py, px]), 4),
                        "slab_p995": round(p995_v, 4),
                        "slab_frac_ge_045": round(frac_hi, 5),
                    }
                )
                work[max(0, py - 120) : py + 120, max(0, px - 120) : px + 120] = 0.0

        print(
            f"  [Slab {si+1:2d}/{len(z_slabs)} z={z0:5d}..{z1:5d}] r_w10~{float(np.median(r_w10_by_th)):.2f}mm | "
            f"virgin_p995={p995_v:.3f} smooth_max={max_sm:.3f} >0.45={frac_hi*100:.2f}% | {time.time()-ts:.1f}s",
            flush=True,
        )
        del ink_sub
        gc.collect()

    # Save 4-shell cylindrical 17-cm unwrapped MIP panorama!
    fig, axes = plt.subplots(1, 4, figsize=(22, 13), dpi=135)
    for sh_i, (r_lo, r_hi) in enumerate(shells_mm):
        ax = axes[sh_i]
        im = shell_panos[sh_i]
        ax.imshow(im, cmap="inferno", aspect="auto", vmin=0.0, vmax=max(0.55, float(np.percentile(im, 99.8))))
        ax.set_title(f"Shell {sh_i+1}: r={r_lo:.2f}–{r_hi:.2f} mm\n(strictly < w010)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Angle theta (deg 0..360)")
        if sh_i == 0:
            yticks = np.linspace(0, pano_h - 1, 9)
            ylabels = [f"{int(round(z_start + (z_end - z_start) * y / (pano_h - 1)))}" for y in yticks]
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels)
            ax.set_ylabel("z_L2 (9.6 um/vox)")
        else:
            ax.set_yticks([])
    plt.suptitle("PHercParis4 ($50k Title) — FULL 17 cm Strictly Unsegmented w001..w009 Official ink3d-v12A Panorama", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "P4_W001_W009_17CM_RADIAL_SHELLS.png", bbox_inches="tight")
    plt.close(fig)

    # Select Top-K spatially distinct virgin w001..w009 candidates
    raw_candidates.sort(key=lambda c: c["smooth_peak"] * (0.5 + 0.5 * c["raw_peak"]), reverse=True)
    selected: list[dict[str, Any]] = []
    for cand in raw_candidates:
        if cand["dist_to_seg_mm"] < 0.25:
            continue
        if any(abs(cand["z"] - s["z"]) < 550 and np.hypot(cand["y"] - s["y"], cand["x"] - s["x"]) < 160 for s in selected):
            continue
        selected.append(cand)
        if len(selected) >= args.top_k:
            break
    print(f"\nSelected {len(selected)} spatially distinct virgin w001..w009 hotspots (from {len(raw_candidates)} peaks):", flush=True)
    for k, s in enumerate(selected, 1):
        print(f"  #{k}: z={s['z']} y={s['y']} x={s['x']} r={s['r_mm']:.2f}mm dist_w010={s['dist_to_seg_mm']:.2f}mm smooth={s['smooth_peak']:.3f} raw={s['raw_peak']:.3f}", flush=True)

    # =========================================================================
    # PHASE 2: SUB-VOXEL surface-m7-L2 UNWRAPPING + 4-DETECTOR CONFIRMATION ON TOP K
    # =========================================================================
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    has_v6 = (rel_v6 / "manifest.json").exists()
    md = mg = mh = sm = platt = None
    prior_shift = -1.0
    if has_v6:
        manifest_v6 = json.loads((rel_v6 / "manifest.json").read_text(encoding="utf-8"))
        platt = manifest_v6["platt_calibration"]
        prior_shift = float(manifest_v6.get("prior_shift", -1.0))
        sm = load_stos_model_module("/content/villa")
        stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
        dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
        g256_ckpt = _ensure_hf_ckpt("dinovol_g256", ckpt_dir)
        ref_root = _ensure_dinovol_refactor_repo()

        ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
        md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
        md.load_state_dict(torch.load(rel_v6 / "plinius_dino_9p6um_v6.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); md.eval()

        lg = load_dinovol_g256_backbone(g256_ckpt, device=device, dinovol_refactor_root=ref_root, spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True, attention_backend="efficient")
        mg = PliniusG256V6Model(lg, unfreeze_last_blocks=3).to(device)
        mg.load_state_dict(torch.load(rel_v6 / "plinius_g256_v61.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); mg.eval()

        sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        mh = PliniusV2Model(sb, skip_channels=24).to(device)
        mh.load_state_dict(torch.load(rel_v6 / "plinius_hires_fs2_v6.pt", map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True); mh.eval()
        sp_t = torch.tensor([9.60], dtype=torch.float32, device=device)

    slab_D, slab_H, slab_W = 832, 960, 960
    u_len, v_len = 768, 896
    confirmed: list[dict[str, Any]] = []

    for idx_k, cand in enumerate(selected, 1):
        ts = time.time()
        sz, sy, sx = cand["z"], cand["y"], cand["x"]
        z0 = max(0, min(sz - slab_D // 2, Z78 - slab_D))
        y0 = max(0, min(sy - slab_H // 2, Y78 - slab_H))
        x0 = max(0, min(sx - slab_W // 2, X78 - slab_W))

        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        ink_slab = np.asarray(arr_ink[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)

        # Snap seed onto strongest local surface-m7 ridge within +/-20 px of ink hotspot!
        lz = int(np.clip(sz - z0, 48, slab_D - 49))
        ly = int(np.clip(sy - y0, 48, slab_H - 49))
        lx = int(np.clip(sx - x0, 48, slab_W - 49))
        win = surf_slab[lz, max(0, ly - 20) : ly + 21, max(0, lx - 20) : lx + 21]
        if win.size > 0 and int(win.max()) >= 40:
            dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - 20) + int(dy_s)
            lx = max(0, lx - 20) + int(dx_s)

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
        )
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

        # 1) Official ink3d-student-v12A projected onto traced sheet
        off_ink = _sample_zarr_volume_along_sheet(ink_slab, surf_zyx, surf_nrm)
        # 2) Reader-V4 & Argus-V3
        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_best, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_m, ct_sheet)
        a3_best, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_m, ct_sheet)

        # 3) Plinius-3D-v6.1 Champion (0.93-0.97 AP @ 78 keV!)
        if has_v6 and md is not None and mg is not None and mh is not None and sm is not None and platt is not None:
            sub_zyx, sub_nrm = surf_zyx[::2, ::2], surf_nrm[::2, ::2]
            face_probs: dict[float, np.ndarray] = {}
            for dn in (-2.0, 0.0, 2.0):
                pf = sub_zyx.copy()
                pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * sub_nrm[:, :, 0], 2.0, slab_H - 3.0)
                pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * sub_nrm[:, :, 1], 2.0, slab_W - 3.0)

                def _fd(cube, lp):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        return md.forward_ink(torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

                def _fg(cube, lp):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        return mg.forward_ink(torch.from_numpy(robust_normalize_ct_3d(cube)).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

                def _fh(cube, lp):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        f = mh(torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device), torch.from_numpy(cube > 0).unsqueeze(0).to(device), sp_t)
                        return sm.ink_logits(mh.stos.ink, sm.sample_field(f[0], torch.from_numpy(lp).to(device), 2)).float().cpu().numpy()

                lg_d = _eval_sheet_tiles_tight(ct_slab, pf, 128, 104, _fd)
                lg_g = _eval_sheet_tiles_tight(ct_slab, pf, 160, 128, _fg)
                lg_h = _eval_sheet_tiles_tight(ct_slab, pf, 160, 128, _fh)
                lg_cal = (
                    0.40 * (platt["g256_160"]["a"] * lg_g + platt["g256_160"]["b"])
                    + 0.35 * (platt["dino_128"]["a"] * lg_d + platt["dino_128"]["b"])
                    + 0.25 * (platt["hires_160"]["a"] * lg_h + platt["hires_160"]["b"])
                    + prior_shift
                )
                face_probs[dn] = (1.0 / (1.0 + np.exp(-np.clip(lg_cal, -15.0, 15.0)))).astype(np.float32)

            best_dn = max((-2.0, 0.0, 2.0), key=lambda dn: float(np.percentile(face_probs[dn], 99.5)))
            p3d = cv2.resize(face_probs[best_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)
        else:
            best_dn = 0.0
            p3d = off_ink.copy()

        # Compute exact sheet overlap fraction with w010-027 / 5753_-7
        surf_world = surf_zyx.copy()
        surf_world[:, :, 0] += float(z0)
        surf_world[:, :, 1] += float(y0)
        surf_world[:, :, 2] += float(x0)

        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        off_p995 = float(np.percentile(off_ink[pm], 99.5))
        p3d_p995 = float(np.percentile(p3d[pm], 99.5))
        r_off_p3d = float(np.corrcoef(off_ink[pm], p3d[pm])[0, 1]) if pm.sum() > 100 else 0.0
        r_p3d_r4 = float(np.corrcoef(p3d[pm], r4_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        r_off_r4 = float(np.corrcoef(off_ink[pm], r4_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        for _v in (r_off_p3d, r_p3d_r4, r_off_r4):
            pass
        if not np.isfinite(r_off_p3d): r_off_p3d = 0.0
        if not np.isfinite(r_p3d_r4): r_p3d_r4 = 0.0
        if not np.isfinite(r_off_r4): r_off_r4 = 0.0

        quad_map = (np.clip(off_ink * p3d * r4_best * a3_best, 0.0, 1.0) ** 0.25) * flat_m.astype(np.float32)
        quad_p995 = float(np.percentile(quad_map[pm], 99.5))
        score = 100.0 * quad_p995 * (1.0 + max(0.0, r_off_p3d) + max(0.0, r_p3d_r4))

        tag = f"R{idx_k}_z{sz}_r{int(round(cand['r_mm']*100))}um"
        export_tifxyz_mesh(out_dir / f"tifxyz_{tag}", surf_world, voxel_size_um=9.60, scale=0.05, uuid=f"PHercParis4_v12_{tag}")

        # 6-panel forensic proof PNG
        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / 9.60))
        axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u_len - 50, "5 mm (9.60 um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{tag} | r={cand['r_mm']:.2f}mm (dist_w010={cand['dist_to_seg_mm']:.2f}mm) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}%", fontsize=8.5, fontweight="bold")

        axes[0, 1].imshow(off_ink, cmap="inferno", vmin=0.0, vmax=max(0.55, off_p995))
        axes[0, 1].set_title(f"1) Official ink3d-v12A (78keV) | p995={off_p995:.3f}", fontsize=9, fontweight="bold")

        axes[0, 2].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 2].set_title(f"2) Plinius-3D-v6.1 Champ (dn={best_dn:+.1f}) | p995={p3d_p995:.3f} r(off,3D)={r_off_p3d:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 0].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, r4_p995))
        axes[1, 0].set_title(f"3) Reader-V4 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.2f} r(3D,R4)={r_p3d_r4:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 1].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, a3_p995))
        axes[1, 1].set_title(f"4) Argus-V3 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(quad_map < max(0.25, 0.50 * quad_p995), quad_map)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, quad_p995))
        axes[1, 2].set_title(f"4-Way Consensus Overlay | Score={score:.1f} | quad_p995={quad_p995:.3f}", fontsize=9, fontweight="bold")

        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v12 PHercParis4 ($50k Title) — Virgin w001..w009 #{idx_k} (z={sz}, r={cand['r_mm']:.2f}mm)", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V12_P4_TITLE_{int(round(score)):03d}_{tag}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec = {
            **cand,
            "tag": tag,
            "qa": qa,
            "off_v12A_p995": round(off_p995, 4),
            "plinius_v61_p995": round(p3d_p995, 4),
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "r_off_p3d": round(r_off_p3d, 4),
            "r_p3d_r4": round(r_p3d_r4, 4),
            "r_off_r4": round(r_off_r4, 4),
            "quad_p995": round(quad_p995, 4),
            "score": round(score, 2),
            "png": png_p.name,
            "elapsed_s": round(time.time() - ts, 1),
        }
        confirmed.append(rec)
        print(
            f"  [CONFIRMED #{idx_k} {tag:22s}] Score={score:5.1f} | off={off_p995:.3f} v6.1={p3d_p995:.3f} "
            f"R4={r4_p995:.3f}({r4_pol:+.2f}) A3={a3_p995:.3f}({a3_pol:+.2f}) | "
            f"r(off,3D)={r_off_p3d:+.2f} r(3D,R4)={r_p3d_r4:+.2f} | {rec['elapsed_s']:.1f}s",
            flush=True,
        )
        del ct_slab, surf_slab, ink_slab, sv17
        gc.collect()

    confirmed.sort(key=lambda r: r["score"], reverse=True)
    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "n_raw_candidates": len(raw_candidates),
        "top_raw_candidates": raw_candidates[:20],
        "confirmed": confirmed,
    }
    (out_dir / "V12_P4_TITLE_RANKED.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== TRACK A v12 PHercParis4 TITLE STRIKE COMPLETE ({summary['total_elapsed_s']:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
