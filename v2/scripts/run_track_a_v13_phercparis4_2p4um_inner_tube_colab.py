"""Track A v13A (acc1) — $50,000 PHerc. Paris. 4 Title Prize:
High-Resolution 4.8 um & 2.4 um Non-Wrapping Inner-Tube Unwrapping of `w001..w009` + `R3_z2332`!

Fixes the exact geometric failure uncovered in Track A v12 (`R6_z7356_r104um`):
  - At `r = 0.5..1.4 mm` (`w001..w009` strictly inside `w010-027`), tube circumference is only
    ~3.1..8.8 mm, so an 8.6 mm wide 9.6 um sheet wrapped back around the tube onto itself.
  - v13A upgrades to `4.8 um` (`L1`, 2x sharper) CT + official `surface-recto-2um-ps256-L0` (recto-only
    surface prediction!) + official `4.8 um` `ink3d-student-v12A` + official `2.4 um` `ink3d-v3-78k-fullsup`
    using NARROW `2.45 mm` wide (`896x512` @ 4.8 um) non-wrapping strips across the 6 strongest
    strictly-inside-`w010` hotspots (`z_L2 = 7356, 8070, 8952, 14782, 14224, 3648`), PLUS a wide
    `4.8 um` + native `2.4 um` zoom on `R3_z2332` (our v12 Score=101.9 confirmed multi-row ink hit)!
  - Also renders `P4_W001_W009_AXIAL_FORENSICS.png` showing native `4.8 um` axial `(y, x)` slices
    at all 6 inner-core Z heights overlaid with `w010-027` boundary + umbilicus + `ink3d-v12A`.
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
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _pick_best_2d_dir  # type: ignore


# Verified strictly-inside-w010 (w001..w009) peaks + R3_z2332 (in L2 = 9.6 um coordinates)
TARGETS_L2: tuple[dict[str, Any], ...] = (
    {"tag": "W001_z7356_r104", "z2": 7356, "y2": 3525, "x2": 4535, "r_mm": 1.04, "dist_mm": 0.81, "narrow": True},
    {"tag": "W001_z8070_r093", "z2": 8070, "y2": 3494, "x2": 4658, "r_mm": 0.93, "dist_mm": 0.51, "narrow": True},
    {"tag": "W001_z8952_r121", "z2": 8952, "y2": 3483, "x2": 4860, "r_mm": 1.21, "dist_mm": 0.59, "narrow": True},
    {"tag": "W001_z14782_r056", "z2": 14782, "y2": 4528, "x2": 4409, "r_mm": 0.56, "dist_mm": 0.34, "narrow": True},
    {"tag": "W001_z14224_r136", "z2": 14224, "y2": 4411, "x2": 4513, "r_mm": 1.36, "dist_mm": 0.34, "narrow": True},
    {"tag": "W001_z3648_r099", "z2": 3648, "y2": 4582, "x2": 3568, "r_mm": 0.99, "dist_mm": 0.45, "narrow": True},
    {"tag": "LOWER_R3_z2332_r339", "z2": 2332, "y2": 5625, "x2": 3321, "r_mm": 3.39, "dist_mm": 2.09, "narrow": False},
)


def _load_seg_xyz(root: str, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import tifffile  # type: ignore

    xs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/x.tif"))).ravel().astype(np.float32)
    ys = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/y.tif"))).ravel().astype(np.float32)
    zs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/z.tif"))).ravel().astype(np.float32)
    ok = (xs > 0) & (ys > 0) & (zs > 0)
    return zs[ok], ys[ok], xs[ok]


def _max_project_along_sheet(
    vol_slab: np.ndarray,
    surf_zyx: np.ndarray,
    surf_nrm: np.ndarray,
    offsets: tuple[float, ...] = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0),
) -> np.ndarray:
    D, H, W = vol_slab.shape
    out = np.zeros(surf_zyx.shape[:2], dtype=np.float32)
    zz = np.clip(np.rint(surf_zyx[:, :, 0]).astype(np.int32), 0, D - 1)
    for dn in offsets:
        yy = np.clip(np.rint(surf_zyx[:, :, 1] + dn * surf_nrm[:, :, 0]).astype(np.int32), 0, H - 1)
        xx = np.clip(np.rint(surf_zyx[:, :, 2] + dn * surf_nrm[:, :, 1]).astype(np.int32), 0, W - 1)
        np.maximum(out, vol_slab[zz, yy, xx].astype(np.float32) / 255.0, out=out)
    return out


def _sample_v3_2p4um_along_l1_sheet(
    arr_v3_l0: Any,
    surf_world_l1: np.ndarray,
    surf_nrm_l1: np.ndarray,
) -> np.ndarray:
    """Sample official 2.4 um ink3d-v3-78k-fullsup directly onto a 4.8 um traced sheet (in 2x world coords)."""
    Z0, Y0, X0 = (int(v) for v in arr_v3_l0.shape)
    # Bounding box in L0 (2.4 um = 2 * L1)
    zmin = max(0, int(np.floor(surf_world_l1[:, :, 0].min() * 2.0)) - 6)
    zmax = min(Z0, int(np.ceil(surf_world_l1[:, :, 0].max() * 2.0)) + 7)
    ymin = max(0, int(np.floor(surf_world_l1[:, :, 1].min() * 2.0)) - 12)
    ymax = min(Y0, int(np.ceil(surf_world_l1[:, :, 1].max() * 2.0)) + 13)
    xmin = max(0, int(np.floor(surf_world_l1[:, :, 2].min() * 2.0)) - 12)
    xmax = min(X0, int(np.ceil(surf_world_l1[:, :, 2].max() * 2.0)) + 13)
    # Keep memory bounded (read stride-2 if box > 1.2 GB; usually ~400-800 MB for narrow strip!)
    est_bytes = (zmax - zmin) * (ymax - ymin) * (xmax - xmin)
    st = 2 if est_bytes > 900_000_000 else 1
    sub = np.asarray(arr_v3_l0[zmin:zmax:st, ymin:ymax:st, xmin:xmax:st], dtype=np.uint8)
    Ds, Hs, Ws = sub.shape
    out = np.zeros(surf_world_l1.shape[:2], dtype=np.float32)
    zz = np.clip(np.rint((surf_world_l1[:, :, 0] * 2.0 - zmin) / st).astype(np.int32), 0, Ds - 1)
    for dn in (-4.0, -2.0, 0.0, 2.0, 4.0):
        yy = np.clip(np.rint((surf_world_l1[:, :, 1] * 2.0 + dn * surf_nrm_l1[:, :, 0] - ymin) / st).astype(np.int32), 0, Hs - 1)
        xx = np.clip(np.rint((surf_world_l1[:, :, 2] * 2.0 + dn * surf_nrm_l1[:, :, 1] - xmin) / st).astype(np.int32), 0, Ws - 1)
        np.maximum(out, sub[zz, yy, xx].astype(np.float32) / 255.0, out=out)
    del sub
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v13A: PHercParis4 4.8um/2.4um Inner-Tube Unwrap")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v13_p4_2p4um"))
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
    root = S3_PUBLIC_ROOT.rstrip("/")
    print(f"=== TRACK A v13A: PHercParis4 4.8um/2.4um NON-WRAPPING INNER-TUBE TITLE STRIKE | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    # Load umbilicus (L0 -> L1 = 4.8 um) & w010-027 points (L2 -> L1 = 2x)
    umb = json.loads(fetch_s3_bytes_safe(f"{root}/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"))["control_points"]
    u_z1 = np.array([p["z"] / 2.0 for p in umb], dtype=np.float32)
    u_y1 = np.array([p["y"] / 2.0 for p in umb], dtype=np.float32)
    u_x1 = np.array([p["x"] / 2.0 for p in umb], dtype=np.float32)

    ex_z1, ex_y1, ex_x1 = _load_seg_xyz(root, "PHercParis4/segments/20260701183124-w010-027/mesh/intermediate/tifxyz_normalized")
    ex_z1 *= 2.0; ex_y1 *= 2.0; ex_x1 *= 2.0  # L2 -> L1 (4.8 um)

    # Open 4.8 um (L1) CT, recto-only surface prediction, official ink3d-v12A, and 2.4 um (L0) ink3d-v3-78k!
    arr_ct_l1 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", resolution=1)
    arr_recto_l1 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr", resolution=1)
    arr_ink_v12a_l1 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr", resolution=0)
    arr_ink_v3_l0 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr", resolution=0)
    Z1, Y1, X1 = (int(v) for v in arr_ct_l1.shape)
    print(f"Opened 4.8um L1 volumes: ct={arr_ct_l1.shape} recto={arr_recto_l1.shape} v12A={arr_ink_v12a_l1.shape} | 2.4um v3={arr_ink_v3_l0.shape}", flush=True)

    # =========================================================================
    # PART 1: AXIAL FORENSIC INSPECTION OF ALL 6 STRICTLY-INSIDE-w010 Z HEIGHTS @ 4.8 um
    # =========================================================================
    print("\n--- PART 1: 4.8 um Axial Forensics of Innermost Core (w001..w009) ---", flush=True)
    fig_ax, axes_ax = plt.subplots(2, 3, figsize=(20, 12.5), dpi=135)
    for i, tgt in enumerate(TARGETS_L2[:6]):
        zt1 = tgt["z2"] * 2
        uy1 = int(round(float(np.interp(zt1, u_z1, u_y1))))
        ux1 = int(round(float(np.interp(zt1, u_z1, u_x1))))
        half = 480  # 960x960 = 4.6 x 4.6 mm zoomed straight into umbilicus + w001..w010!
        y0 = max(0, min(uy1 - half, Y1 - 2 * half))
        x0 = max(0, min(ux1 - half, X1 - 2 * half))
        ct_sl = np.asarray(arr_ct_l1[zt1, y0 : y0 + 2 * half, x0 : x0 + 2 * half], dtype=np.uint8)
        ink_sl = np.asarray(arr_ink_v12a_l1[max(0, zt1 - 8) : min(Z1, zt1 + 9), y0 : y0 + 2 * half, x0 : x0 + 2 * half], dtype=np.uint8).max(axis=0).astype(np.float32) / 255.0
        ax = axes_ax[i // 3, i % 3]
        lo, hi = np.percentile(ct_sl, [2, 98])
        ax.imshow(ct_sl, cmap="gray", vmin=lo, vmax=hi)
        ax.imshow(np.ma.masked_where(ink_sl < 0.35, ink_sl), cmap="inferno", alpha=0.65, vmin=0.25, vmax=0.95)
        # Overlay w010-027 points in cyan & umbilicus in green & target seed in lime star
        near = (np.abs(ex_z1 - zt1) <= 24) & (ex_y1 >= y0) & (ex_y1 < y0 + 2 * half) & (ex_x1 >= x0) & (ex_x1 < x0 + 2 * half)
        if np.any(near):
            ax.scatter(ex_x1[near] - x0, ex_y1[near] - y0, s=1.5, c="#38bdf8", alpha=0.65, label="w010-027")
        ax.plot(ux1 - x0, uy1 - y0, "g+", ms=12, mew=2.5)
        ax.plot(tgt["x2"] * 2 - x0, tgt["y2"] * 2 - y0, "o", mec="#22c55e", mfc="none", ms=11, mew=2.2)
        ax.set_title(f"{tgt['tag']} (z_L1={zt1}, r={tgt['r_mm']:.2f}mm)\nCyan=w010-027 | Green+=umbilicus | Circle=target", fontsize=9, fontweight="bold")
        ax.axis("off")
    plt.suptitle("PHercParis4 ($50k Title) — 4.8 um Axial Forensics of Innermost Unsegmented Core (w001..w009)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_ax.savefig(out_dir / "P4_W001_W009_AXIAL_FORENSICS.png", bbox_inches="tight")
    plt.close(fig_ax)
    print("Saved P4_W001_W009_AXIAL_FORENSICS.png", flush=True)

    # =========================================================================
    # PART 2: HIGH-RES 4.8 um RECTO-ONLY NARROW NON-WRAPPING STRIPS + 2.4 um INK
    # =========================================================================
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    results: list[dict[str, Any]] = []
    for idx_t, tgt in enumerate(TARGETS_L2, 1):
        ts = time.time()
        tag = tgt["tag"]
        sz1, sy1, sx1 = tgt["z2"] * 2, tgt["y2"] * 2, tgt["x2"] * 2
        if tgt["narrow"]:
            # Narrow 2.45 mm wide strip @ 4.8 um -> NEVER wraps around r=1 mm tube!
            slab_D, slab_H, slab_W = 960, 704, 704
            u_len, v_len = 896, 512  # 4.30 mm tall x 2.46 mm wide
        else:
            # Wide 4.8 um unwrap on R3_z2332 (r = 3.39 mm)
            slab_D, slab_H, slab_W = 960, 1088, 1088
            u_len, v_len = 896, 1024  # 4.30 mm x 4.92 mm

        z0 = max(0, min(sz1 - slab_D // 2, Z1 - slab_D))
        y0 = max(0, min(sy1 - slab_H // 2, Y1 - slab_H))
        x0 = max(0, min(sx1 - slab_W // 2, X1 - slab_W))

        ct_slab = np.asarray(arr_ct_l1[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_recto_l1[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        ink_v12a_slab = np.asarray(arr_ink_v12a_l1[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)

        lz = int(np.clip(sz1 - z0, 48, slab_D - 49))
        ly = int(np.clip(sy1 - y0, 48, slab_H - 49))
        lx = int(np.clip(sx1 - x0, 48, slab_W - 49))
        # Snap seed onto strongest local recto-only surface ridge within +/-28 px (~0.13 mm)
        win = surf_slab[lz, max(0, ly - 28) : ly + 29, max(0, lx - 28) : lx + 29]
        if win.size > 0 and int(win.max()) >= 40:
            dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - 28) + int(dy_s)
            lx = max(0, lx - 28) + int(dx_s)

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
        )
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

        # Project BOTH official 4.8um v12A AND official 2.4um v3-78k-fullsup onto the exact traced sheet!
        ink_v12a = _max_project_along_sheet(ink_v12a_slab, surf_zyx, surf_nrm)
        surf_world_l1 = surf_zyx.copy()
        surf_world_l1[:, :, 0] += float(z0)
        surf_world_l1[:, :, 1] += float(y0)
        surf_world_l1[:, :, 2] += float(x0)
        ink_v3_2p4 = _sample_v3_2p4um_along_l1_sheet(arr_ink_v3_l0, surf_world_l1, surf_nrm)

        # Downsample SV17 2x spatially to 9.6 um for Reader-V4 & Argus-V3 (matches their 8-9 um training scale!)
        sv17_ds = np.stack([cv2.resize(sv17[k], (v_len // 2, u_len // 2), interpolation=cv2.INTER_AREA) for k in range(17)], axis=0)
        flat_ds = cv2.resize(flat_m.astype(np.uint8), (v_len // 2, u_len // 2), interpolation=cv2.INTER_NEAREST) > 0
        ct_ds = cv2.resize(ct_sheet, (v_len // 2, u_len // 2), interpolation=cv2.INTER_AREA)
        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17_ds, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17_ds, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_ds, ct_ds)
        a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_ds, ct_ds)
        r4_up = cv2.resize(r4_b, (v_len, u_len), interpolation=cv2.INTER_LINEAR)
        a3_up = cv2.resize(a3_b, (v_len, u_len), interpolation=cv2.INTER_LINEAR)

        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        v12_p995 = float(np.percentile(ink_v12a[pm], 99.5))
        v3_p995 = float(np.percentile(ink_v3_2p4[pm], 99.5))
        r_v12_v3 = float(np.corrcoef(ink_v12a[pm], ink_v3_2p4[pm])[0, 1]) if pm.sum() > 100 else 0.0
        r_v12_r4 = float(np.corrcoef(ink_v12a[pm], r4_up[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_v12_v3): r_v12_v3 = 0.0
        if not np.isfinite(r_v12_r4): r_v12_r4 = 0.0
        cons = np.sqrt(np.clip(ink_v12a * ink_v3_2p4, 0.0, 1.0)) * flat_m.astype(np.float32)
        cons_p995 = float(np.percentile(cons[pm], 99.5))

        export_tifxyz_mesh(out_dir / f"tifxyz_{tag}", surf_world_l1, voxel_size_um=4.80, scale=0.05, uuid=f"PHercParis4_v13_{tag}")

        # 6-panel crisp high-res 4.8 um / 2.4 um proof!
        fig, axes = plt.subplots(2, 3, figsize=(19, 12), dpi=145)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(2000.0 / 4.80))
        axes[0, 0].plot([24, 24 + sb_px], [u_len - 24, u_len - 24], color="#22c55e", lw=4)
        axes[0, 0].text(24 + sb_px / 2, u_len - 42, "2 mm (4.8 um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{tag} | r={tgt['r_mm']:.2f}mm (dist_w010={tgt['dist_mm']:.2f}mm)\nlock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=8.5, fontweight="bold")

        axes[0, 1].imshow(ink_v12a, cmap="inferno", vmin=0.0, vmax=max(0.55, v12_p995))
        axes[0, 1].set_title(f"1) Official 4.8um ink3d-v12A | p995={v12_p995:.3f}", fontsize=9, fontweight="bold")

        axes[0, 2].imshow(ink_v3_2p4, cmap="inferno", vmin=0.0, vmax=max(0.55, v3_p995))
        axes[0, 2].set_title(f"2) Official 2.4um ink3d-v3-78k | p995={v3_p995:.3f} r(v12,v3)={r_v12_v3:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 0].imshow(r4_up, cmap="gray", vmin=0.0, vmax=max(0.55, r4_p995))
        axes[1, 0].set_title(f"3) Reader-V4 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.2f} r(v12,R4)={r_v12_r4:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 1].imshow(cons, cmap="inferno", vmin=0.0, vmax=max(0.50, cons_p995))
        axes[1, 1].set_title(f"Dual 3D Consensus (v12A x v3-2.4um)^0.5 | p995={cons_p995:.3f}", fontsize=9, fontweight="bold")

        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(cons < max(0.30, 0.50 * cons_p995), cons)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.20, vmax=max(0.65, cons_p995))
        axes[1, 2].set_title(f"Overlay on 4.8um Recto CT | A3={a3_p995:.2f}({a3_pol:+.2f})", fontsize=9, fontweight="bold")

        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v13A PHercParis4 ($50k Title) — 4.8um/2.4um Recto Strip: {tag}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V13A_P4_{idx_t:02d}_{tag}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec = {
            **tgt,
            "qa": qa,
            "v12a_p995": round(v12_p995, 4),
            "v3_2p4um_p995": round(v3_p995, 4),
            "cons_p995": round(cons_p995, 4),
            "r_v12_v3": round(r_v12_v3, 4),
            "r_v12_r4": round(r_v12_r4, 4),
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "png": png_p.name,
            "elapsed_s": round(time.time() - ts, 1),
        }
        results.append(rec)
        print(
            f"  [{idx_t}/{len(TARGETS_L2)} {tag:20s}] lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}% | "
            f"v12A={v12_p995:.3f} v3_2p4={v3_p995:.3f} r(v12,v3)={r_v12_v3:+.2f} | R4={r4_p995:.3f}({r4_pol:+.2f}) | {rec['elapsed_s']:.1f}s",
            flush=True,
        )
        del ct_slab, surf_slab, ink_v12a_slab, sv17
        gc.collect()

    (out_dir / "V13A_P4_2P4UM_RESULTS.json").write_text(
        json.dumps({"results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v13A PHercParis4 4.8um/2.4um COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
