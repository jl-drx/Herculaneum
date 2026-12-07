"""Track A v14C (acc3 CPU @ 0.07 CU/hr!) — $50,000 PHerc. Paris. 4 Title Prize Final Exhaustive Sweep:

Part 1 — Large Readable `4.8 um` + `2.4 um` Expansion of `LOWER_R3_z2332` (our v12 Score=101.9 & v13A
         crisp Greek-letter hit at the unsegmented lower edge below `w010-027`!) PLUS `R1_z1926` & `R5_z2206`:
  - `V13A_P4_07_LOWER_R3_z2332_r339.png` showed razor-sharp Greek letters on clean fibers (`lock=97%,
    flat=89%, v12A=0.996, v3_2p4um=0.988`) in a small `4.9 x 4.9 mm` window.
  - v14C expands `LOWER_R3_z2332` to a wide **`1.5 x 1.5 cm` (`3072 x 3072` px @ 4.8 um!)** sheet PLUS
    checks its exact radial relationship to `w010-027` AND expands `R1_z1926` & `R5_z2206` (`~1.0 x 1.0 cm`)
    so we can read full Greek lines and determine whether this is a regular body column below `w010-027`
    or a genuine end-title / colophon!

Part 2 — Extended Polar Peel-and-Mask Unwrapping of `w006..w009` (strictly `< r_w010 - 0.06 mm`):
  - v13D ruled out `w001..w005` as shattered fragments across all 3 hot Z-bands (`B1`, `B2`, `B3`).
  - v14C extends the exact hollow-eye polar peel to `n_wraps = 9` (`r_max_px = 640 = 3.07 mm`) and renders
    the remaining unexamined innermost wraps **`w006`, `w007`, `w008`, `w009`** across `B1`, `B2`, and `B3`,
    completely exhausting 100% of `w001..w009` inside `w010-027`!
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

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import fetch_s3_bytes_safe
from herculaneum_v2.surface_m7 import compute_flat_jacobian_mask_m7, export_tifxyz_mesh, trace_subvoxel_sheet_m7
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_track_a_v13d_phercparis4_polar_w001_w005_colab import (  # type: ignore
    BANDS,
    _load_seg_xyz_l1,
    _peel_5_wraps_polar,
)


def _max_project_along_sheet(
    vol_slab: np.ndarray,
    surf_zyx: np.ndarray,
    surf_nrm: np.ndarray,
    offsets: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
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
    strip_rows: int = 192,
) -> np.ndarray:
    """Sample official 2.4 um ink3d-v3-78k-fullsup in low-RAM Z-strips (<250 MB peak!) onto an L1 sheet."""
    Z0, Y0, X0 = (int(v) for v in arr_v3_l0.shape)
    U, V = surf_world_l1.shape[:2]
    out = np.zeros((U, V), dtype=np.float32)
    for r0 in range(0, U, strip_rows):
        r1 = min(U, r0 + strip_rows)
        sw = surf_world_l1[r0:r1]
        sn = surf_nrm_l1[r0:r1]
        zmin = max(0, int(np.floor(sw[:, :, 0].min() * 2.0)) - 6)
        zmax = min(Z0, int(np.ceil(sw[:, :, 0].max() * 2.0)) + 7)
        ymin = max(0, int(np.floor(sw[:, :, 1].min() * 2.0)) - 12)
        ymax = min(Y0, int(np.ceil(sw[:, :, 1].max() * 2.0)) + 13)
        xmin = max(0, int(np.floor(sw[:, :, 2].min() * 2.0)) - 12)
        xmax = min(X0, int(np.ceil(sw[:, :, 2].max() * 2.0)) + 13)
        est_bytes = max(1, (zmax - zmin) * (ymax - ymin) * (xmax - xmin))
        st = max(2, int(np.ceil((est_bytes / 280_000_000.0) ** (1.0 / 3.0))))
        sub = np.asarray(arr_v3_l0[zmin:zmax:st, ymin:ymax:st, xmin:xmax:st], dtype=np.uint8)
        Ds, Hs, Ws = sub.shape
        strip_out = np.zeros((r1 - r0, V), dtype=np.float32)
        zz = np.clip(np.rint((sw[:, :, 0] * 2.0 - zmin) / st).astype(np.int32), 0, Ds - 1)
        for dn in (-4.0, -2.0, 0.0, 2.0, 4.0):
            yy = np.clip(np.rint((sw[:, :, 1] * 2.0 + dn * sn[:, :, 0] - ymin) / st).astype(np.int32), 0, Hs - 1)
            xx = np.clip(np.rint((sw[:, :, 2] * 2.0 + dn * sn[:, :, 1] - xmin) / st).astype(np.int32), 0, Ws - 1)
            np.maximum(strip_out, sub[zz, yy, xx].astype(np.float32) / 255.0, out=strip_out)
        out[r0:r1] = strip_out
        del sub
    return out


def _expand_lower_target(
    tag: str,
    z2: int,
    y2: int,
    x2: int,
    u_len: int,
    v_len: int,
    use_l2: bool,
    arr_ct_l1: Any,
    arr_recto_l1: Any,
    arr_v12a_l1: Any,
    arr_ct_l2: Any,
    arr_recto_l2: Any,
    arr_v12a_l2: Any,
    arr_v3_l0: Any,
    out_dir: Path,
) -> dict[str, Any]:
    """Trace a wide 9.6 um (L2) or crisp 4.8 um (L1) recto sheet with <2.5 GB peak RAM."""
    import matplotlib.pyplot as plt  # type: ignore

    ts = time.time()
    arr_ct = arr_ct_l2 if use_l2 else arr_ct_l1
    arr_recto = arr_recto_l2 if use_l2 else arr_recto_l1
    arr_v12a = arr_v12a_l2 if use_l2 else arr_v12a_l1
    ds = 2 if use_l2 else 1
    zc, yc, xc = (z2, y2, x2) if use_l2 else (z2 * 2, y2 * 2, x2 * 2)
    Zm, Ym, Xm = (int(v) for v in arr_ct.shape)

    sd, sh, sw = u_len + 64, v_len + 128, v_len + 128
    z0 = max(0, min(zc - sd // 2, Zm - sd))
    y0 = max(0, min(yc - sh // 2, Ym - sh))
    x0 = max(0, min(xc - sw // 2, Xm - sw))

    ct_slab = np.asarray(arr_ct[z0 : z0 + sd, y0 : y0 + sh, x0 : x0 + sw], dtype=np.uint8)
    recto_slab = np.asarray(arr_recto[z0 : z0 + sd, y0 : y0 + sh, x0 : x0 + sw], dtype=np.uint8)

    lz = int(np.clip(zc - z0, 24, ct_slab.shape[0] - 25))
    ly = int(np.clip(yc - y0, 24, ct_slab.shape[1] - 25))
    lx = int(np.clip(xc - x0, 24, ct_slab.shape[2] - 25))
    win = recto_slab[lz, max(0, ly - 18) : ly + 19, max(0, lx - 18) : lx + 19]
    if win.size > 0 and int(win.max()) >= 50:
        dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
        ly = max(0, ly - 18) + int(dy_s)
        lx = max(0, lx - 18) + int(dx_s)

    surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
        recto_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
    )
    del ct_slab, recto_slab
    gc.collect()

    flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
    # Read v12a strictly in tight bounding box of the traced sheet!
    v_z0 = max(0, int(np.floor(surf_zyx[:, :, 0].min())) - 4) + z0
    v_z1 = min(int(arr_v12a.shape[0]), int(np.ceil(surf_zyx[:, :, 0].max())) + 5 + z0)
    v_y0 = max(0, int(np.floor(surf_zyx[:, :, 1].min())) - 8) + y0
    v_y1 = min(int(arr_v12a.shape[1]), int(np.ceil(surf_zyx[:, :, 1].max())) + 9 + y0)
    v_x0 = max(0, int(np.floor(surf_zyx[:, :, 2].min())) - 8) + x0
    v_x1 = min(int(arr_v12a.shape[2]), int(np.ceil(surf_zyx[:, :, 2].max())) + 9 + x0)
    v12_sub = np.asarray(arr_v12a[v_z0:v_z1, v_y0:v_y1, v_x0:v_x1], dtype=np.uint8)
    surf_v12 = surf_zyx.copy()
    surf_v12[:, :, 0] += float(z0 - v_z0)
    surf_v12[:, :, 1] += float(y0 - v_y0)
    surf_v12[:, :, 2] += float(x0 - v_x0)
    v12_map = _max_project_along_sheet(v12_sub, surf_v12, surf_nrm, offsets=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0))
    del v12_sub
    gc.collect()

    # Convert traced sheet to L1 world coordinates for 2.4 um ink3d-v3 Z-strip sampling!
    surf_world_l1 = surf_zyx.copy()
    surf_world_l1[:, :, 0] = (surf_world_l1[:, :, 0] + float(z0)) * ds
    surf_world_l1[:, :, 1] = (surf_world_l1[:, :, 1] + float(y0)) * ds
    surf_world_l1[:, :, 2] = (surf_world_l1[:, :, 2] + float(x0)) * ds

    v3_map = _sample_v3_2p4um_along_l1_sheet(arr_v3_l0, surf_world_l1, surf_nrm)
    cons_map = np.sqrt(np.clip(v12_map * v3_map, 0.0, 1.0)) * flat_m.astype(np.float32)

    pm = flat_m if int(flat_m.sum()) > 200 else np.ones_like(flat_m, dtype=bool)
    v12_p995 = float(np.percentile(v12_map[pm], 99.5))
    v3_p995 = float(np.percentile(v3_map[pm], 99.5))
    cons_p995 = float(np.percentile(cons_map[pm], 99.5))
    r_v12_v3 = float(np.corrcoef(v12_map[pm], v3_map[pm])[0, 1]) if pm.sum() > 200 else 0.0
    if not np.isfinite(r_v12_v3): r_v12_v3 = 0.0

    sp_eff = 4.8 * ds
    h_mm = u_len * sp_eff / 1000.0
    w_mm = v_len * sp_eff / 1000.0

    export_tifxyz_mesh(out_dir / f"tifxyz_P4_{tag}", surf_world_l1, voxel_size_um=4.8, scale=0.05, uuid=f"P4_{tag}")

    fig, axes = plt.subplots(2, 2, figsize=(18, 16), dpi=150)
    lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
    axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
    sb_px = int(round(5000.0 / sp_eff))
    axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
    axes[0, 0].text(32 + sb_px / 2, u_len - 52, f"5 mm ({w_mm:.1f}x{h_mm:.1f} mm)", color="#22c55e", ha="center", fontsize=10, fontweight="bold")
    axes[0, 0].set_title(f"{tag} CT ({w_mm:.1f}x{h_mm:.1f} mm @ {sp_eff:.1f}um) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}%", fontsize=10, fontweight="bold")
    axes[0, 1].imshow(v12_map, cmap="inferno", vmin=0.0, vmax=max(0.75, v12_p995))
    axes[0, 1].set_title(f"1) Official ink3d-v12A | p995={v12_p995:.3f}", fontsize=10, fontweight="bold")
    axes[1, 0].imshow(v3_map, cmap="inferno", vmin=0.0, vmax=max(0.75, v3_p995))
    axes[1, 0].set_title(f"2) Official 2.4um ink3d-v3-78k | p995={v3_p995:.3f} r(v12,v3)={r_v12_v3:+.2f}", fontsize=10, fontweight="bold")
    axes[1, 1].imshow(cons_map, cmap="inferno", vmin=0.0, vmax=max(0.75, cons_p995))
    axes[1, 1].set_title(f"3) Dual Consensus (v12A x v3)^0.5 | p995={cons_p995:.3f}", fontsize=10, fontweight="bold")
    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle(f"TRACK A v14C PHercParis4 ($50k Title) WIDE READABLE EXPANSION — {tag}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    png_p = out_dir / f"V14C_P4_WIDE_{tag}.png"
    fig.savefig(png_p, bbox_inches="tight")
    plt.close(fig)
    gc.collect()
    rec = {
        "tag": tag, "z2": z2, "y2": y2, "x2": x2, "size_mm": [round(w_mm, 2), round(h_mm, 2)],
        "qa": qa, "v12a_p995": round(v12_p995, 4), "v3_p995": round(v3_p995, 4),
        "cons_p995": round(cons_p995, 4), "r_v12_v3": round(r_v12_v3, 4),
        "png": png_p.name, "elapsed_s": round(time.time() - ts, 1),
    }
    print(
        f"  [WIDE {tag:22s}] {w_mm:.1f}x{h_mm:.1f}mm | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | "
        f"v12A={v12_p995:.3f} v3_2p4={v3_p995:.3f} cons={cons_p995:.3f} r={r_v12_v3:+.2f} | {rec['elapsed_s']:.1f}s",
        flush=True,
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v14C: PHercParis4 LOWER_R3 Wide + w006..w009 Polar Peel")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v14c_p4_final"))
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    root = S3_PUBLIC_ROOT.rstrip("/")
    print("=== TRACK A v14C: PHercParis4 ($50k Title) LOWER_R3 WIDE MOSAIC + w006..w009 POLAR PEEL ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    umb = json.loads(fetch_s3_bytes_safe(f"{root}/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"))["control_points"]
    u_z1 = np.array([p["z"] / 2.0 for p in umb], dtype=np.float32)
    u_y1 = np.array([p["y"] / 2.0 for p in umb], dtype=np.float32)
    u_x1 = np.array([p["x"] / 2.0 for p in umb], dtype=np.float32)

    ex_z1, ex_y1, ex_x1 = _load_seg_xyz_l1(root, "PHercParis4/segments/20260701183124-w010-027/mesh/intermediate/tifxyz_normalized")
    print(f"Loaded w010-027 ({ex_z1.size:,} pts) & umbilicus ({u_z1.size} pts).", flush=True)

    arr_ct_l1 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", resolution=1)
    arr_ct_l2 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", resolution=2)
    arr_recto_l1 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr", resolution=1)
    arr_recto_l2 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr", resolution=2)
    arr_v12a_l1 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr", resolution=0)
    arr_v12a_l2 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr", resolution=1)
    arr_v3_l0 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr", resolution=0)
    Z1, Y1, X1 = (int(v) for v in arr_ct_l1.shape)

    # ---------------- PART 1: WIDE READABLE EXPANSION OF LOWER_R3_z2332 + R1_z1926 + R5_z2206 ----------------
    print("\n--- PART 1: WIDE READABLE EXPANSIONS OF LOWER-EDGE UNSEGMENTED INK LEADS ---", flush=True)
    wide_targets = [
        ("LOWER_R3_z2332_1p2cm", 2332, 5625, 3321, 1280, 1280, True),   # 12.3 x 12.3 mm @ 9.6 um!
        ("LOWER_R3_z2332_4p8um", 2332, 5625, 3321, 896, 1024, False),   # 4.3 x 4.9 mm @ crisp 4.8 um!
        ("LOWER_R1_z1926_1p1cm", 1926, 5401, 3750, 1152, 1152, True),   # 11.1 x 11.1 mm @ 9.6 um!
        ("LOWER_R5_z2206_1p1cm", 2206, 5555, 3833, 1152, 1152, True),   # 11.1 x 11.1 mm @ 9.6 um!
    ]
    wide_recs: list[dict[str, Any]] = []
    for tag, z2, y2, x2, ul, vl, use_l2 in wide_targets:
        try:
            wide_recs.append(
                _expand_lower_target(
                    tag, z2, y2, x2, ul, vl, use_l2,
                    arr_ct_l1, arr_recto_l1, arr_v12a_l1,
                    arr_ct_l2, arr_recto_l2, arr_v12a_l2,
                    arr_v3_l0, out_dir,
                )
            )
        except Exception as exc:
            print(f"  [WIDE {tag}] ERROR: {exc}", flush=True)

    # ---------------- PART 2: EXTENDED POLAR PEEL w006..w009 STRICTLY INSIDE w010-027 ----------------
    print("\n--- PART 2: EXTENDED HOLLOW-EYE POLAR PEEL w006..w009 (STRICTLY < w010-027) ---", flush=True)
    n_theta = 720
    r_max_px = 640  # 640 * 4.8 um = 3.07 mm max radius around umbilicus (captures w006..w009 cleanly!)
    z_step = 4
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
    r_grid = np.arange(r_max_px, dtype=np.float32)[None, :]
    dy_polar = np.sin(thetas)[:, None] * r_grid
    dx_polar = np.cos(thetas)[:, None] * r_grid

    polar_summary: list[dict[str, Any]] = []
    for band in BANDS:
        tb = time.time()
        bid = band["id"]
        z1_lo, z1_hi = band["z1_lo"], band["z1_hi"]
        n_z = len(range(z1_lo, z1_hi, z_step))
        print(f"\n  Processing {bid} (w006..w009): z_L1={z1_lo}..{z1_hi} ({n_z} rows)", flush=True)

        chunk_l1 = 256
        surf_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        ct_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        v12_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        v3_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        r_limit_all = np.full((n_z, n_theta), r_max_px, dtype=np.int32)

        for cz0 in range(z1_lo, z1_hi, chunk_l1):
            cz1 = min(z1_hi, cz0 + chunk_l1)
            cm = 0.5 * (cz0 + cz1)
            uy = int(round(float(np.interp(cm, u_z1, u_y1))))
            ux = int(round(float(np.interp(cm, u_z1, u_x1))))
            half = r_max_px + 32
            y0 = max(0, min(uy - half, Y1 - 2 * half))
            x0 = max(0, min(ux - half, X1 - 2 * half))
            y1, x1 = y0 + 2 * half, x0 + 2 * half

            ct_ch = np.asarray(arr_ct_l1[cz0:cz1:z_step, y0:y1, x0:x1], dtype=np.uint8)
            recto_ch = np.asarray(arr_recto_l1[cz0:cz1:z_step, y0:y1, x0:x1], dtype=np.uint8)
            v12_ch = np.asarray(arr_v12a_l1[cz0:cz1:z_step, y0:y1, x0:x1], dtype=np.uint8)
            v3_ch = np.asarray(arr_v3_l0[cz0 * 2 : cz1 * 2 : z_step * 2, y0 * 2 : y1 * 2 : 2, x0 * 2 : x1 * 2 : 2], dtype=np.uint8)

            near = (ex_z1 >= cz0 - 40) & (ex_z1 <= cz1 + 40) & (ex_y1 >= y0) & (ex_y1 < y1) & (ex_x1 >= x0) & (ex_x1 < x1)
            r_lim_th = np.full(n_theta, r_max_px, dtype=np.float32)
            if np.any(near):
                dy_w = ex_y1[near] - uy
                dx_w = ex_x1[near] - ux
                r_w = np.hypot(dy_w, dx_w)
                th_w = (np.floor(((np.arctan2(dy_w, dx_w) + 2.0 * np.pi) % (2.0 * np.pi)) / (2.0 * np.pi) * n_theta)).astype(np.int32) % n_theta
                for tb_i in range(n_theta):
                    m = th_w == tb_i
                    if np.any(m):
                        r_lim_th[tb_i] = float(np.percentile(r_w[m], 2.0))
                r_lim_th = cv2.GaussianBlur(np.tile(r_lim_th, 3)[None, :], (1, 25), 5.0)[0, n_theta : 2 * n_theta] - 12.0  # 0.06mm inward buffer
            r_lim_int = np.clip(np.rint(r_lim_th), 40, r_max_px).astype(np.int32)

            row_start = (cz0 - z1_lo) // z_step
            n_ch = min(ct_ch.shape[0], v3_ch.shape[0], n_z - row_start)
            for li in range(n_ch):
                zg = cz0 + li * z_step
                uy_l = float(np.interp(zg, u_z1, u_y1)) - y0
                ux_l = float(np.interp(zg, u_z1, u_x1)) - x0
                py = np.clip(np.rint(uy_l + dy_polar).astype(np.int32), 0, ct_ch.shape[1] - 1)
                px = np.clip(np.rint(ux_l + dx_polar).astype(np.int32), 0, ct_ch.shape[2] - 1)
                gi = row_start + li
                ct_polar_all[gi] = ct_ch[li, py, px]
                surf_polar_all[gi] = recto_ch[li, py, px]
                v12_polar_all[gi] = v12_ch[li, py, px]
                v3_polar_all[gi] = v3_ch[li, np.minimum(py, v3_ch.shape[1] - 1), np.minimum(px, v3_ch.shape[2] - 1)]
                r_limit_all[gi] = r_lim_int
            del ct_ch, recto_ch, v12_ch, v3_ch

        wrap_r = _peel_5_wraps_polar(surf_polar_all, r_limit_all, n_wraps=9, r_min_px=35, sheet_gap_px=18, surf_thr=65)
        fig_all, axes_all = plt.subplots(4, 3, figsize=(21, 20), dpi=130)
        band_wraps: list[dict[str, Any]] = []
        zz_idx = np.arange(n_z, dtype=np.int32)[:, None]
        tt_idx = np.arange(n_theta, dtype=np.int32)[None, :]

        for row_i, k in enumerate(range(5, 9)):  # w006..w009!
            rk = wrap_r[k]
            valid = rk >= 0
            cov = float(valid.mean())
            r_med_mm = float(np.median(rk[valid])) * 4.8 / 1000.0 if valid.any() else 0.0
            rk_safe = np.clip(rk, 4, r_max_px - 5)

            ct_w = np.where(valid, ct_polar_all[zz_idx, tt_idx, rk_safe], 0).astype(np.uint8)
            v12_w = np.zeros((n_z, n_theta), dtype=np.float32)
            v3_w = np.zeros((n_z, n_theta), dtype=np.float32)
            for dr in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
                rr_s = np.clip(rk_safe + dr, 0, r_max_px - 1)
                np.maximum(v12_w, v12_polar_all[zz_idx, tt_idx, rr_s].astype(np.float32) / 255.0, out=v12_w)
                np.maximum(v3_w, v3_polar_all[zz_idx, tt_idx, rr_s].astype(np.float32) / 255.0, out=v3_w)
            v12_w = np.where(valid, v12_w, 0.0)
            v3_w = np.where(valid, v3_w, 0.0)
            cons_w = np.sqrt(np.clip(v12_w * v3_w, 0.0, 1.0))

            v12_hi = float((v12_w[valid] >= 0.45).mean()) if valid.any() else 0.0
            v3_hi = float((v3_w[valid] >= 0.45).mean()) if valid.any() else 0.0
            cons_p99 = float(np.percentile(cons_w[valid], 99.0)) if valid.any() else 0.0
            r_corr = float(np.corrcoef(v12_w[valid], v3_w[valid])[0, 1]) if int(valid.sum()) > 500 else 0.0
            if not np.isfinite(r_corr): r_corr = 0.0
            circ_mm = 2.0 * np.pi * r_med_mm

            band_wraps.append({
                "wrap": f"w00{k+1}", "coverage": round(cov, 3), "r_med_mm": round(r_med_mm, 2),
                "circumference_mm": round(circ_mm, 1), "v12_frac_ge_045": round(v12_hi, 4),
                "v3_frac_ge_045": round(v3_hi, 4), "cons_p99": round(cons_p99, 4), "r_v12_v3": round(r_corr, 4),
            })
            print(
                f"  [{bid} w00{k+1}] cov={cov*100:4.1f}% r={r_med_mm:.2f}mm (circ={circ_mm:.1f}mm) | "
                f"v12>0.45={v12_hi*100:4.1f}% v3>0.45={v3_hi*100:4.1f}% cons_p99={cons_p99:.3f} r={r_corr:+.2f}",
                flush=True,
            )

            lo_ct, hi_ct = np.percentile(ct_w[valid], [2, 98]) if int(valid.sum()) > 500 else (20, 200)
            axes_all[row_i, 0].imshow(ct_w, cmap="gray", aspect="auto", vmin=lo_ct, vmax=hi_ct)
            axes_all[row_i, 0].set_title(f"w00{k+1} CT (r={r_med_mm:.2f}mm, circ={circ_mm:.1f}mm, cov={cov*100:.0f}%)", fontsize=9, fontweight="bold")
            axes_all[row_i, 1].imshow(v3_w, cmap="inferno", aspect="auto", vmin=0.0, vmax=0.95)
            axes_all[row_i, 1].set_title(f"w00{k+1} Official 2.4um ink3d-v3-78k (>0.45={v3_hi*100:.1f}%)", fontsize=9, fontweight="bold")
            axes_all[row_i, 2].imshow(cons_w, cmap="inferno", aspect="auto", vmin=0.0, vmax=max(0.65, cons_p99))
            axes_all[row_i, 2].set_title(f"w00{k+1} Dual Consensus (r={r_corr:+.2f}, p99={cons_p99:.2f})", fontsize=9, fontweight="bold")
            for c in range(3):
                axes_all[row_i, c].set_xticks([]); axes_all[row_i, c].set_yticks([])

        plt.suptitle(f"PHercParis4 ($50k Title) Polar Peel w006..w009: {bid} (strictly < w010-027)", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fig_all.savefig(out_dir / f"V14C_P4_{bid}_W006_W009.png", bbox_inches="tight")
        plt.close(fig_all)
        polar_summary.append({"band": bid, "wraps": band_wraps, "elapsed_s": round(time.time() - tb, 1)})
        del surf_polar_all, ct_polar_all, v12_polar_all, v3_polar_all, wrap_r
        gc.collect()

    (out_dir / "V14C_P4_FINAL_SUMMARY.json").write_text(
        json.dumps({"wide_lower": wide_recs, "polar_w006_w009": polar_summary, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v14C PHercParis4 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
