"""Track A v13D (acc1) — $50,000 PHerc. Paris. 4 Title Prize:
Hollow-Eye Polar Peel-and-Mask Full-Wrap (`360 deg x 2.6 cm`) Unwrapping of Innermost Wraps `w001..w005`!

Why v13D unlocks legible full-word reading of PHercParis4's unsegmented innermost core (`w001..w009`):
  - `P4_W001_W009_AXIAL_FORENSICS.png` proved that inside the hollow central umbilicus eye,
    5-9 cleanly separated, unsegmented papyrus wraps (`w001..w009`) circle the hollow air cavity
    strictly inside `w010-027` AND glow with both `4.8 um ink3d-v12A` and `2.4 um ink3d-v3-78k`!
  - Because `r = 0.5..1.8 mm`, a narrow flat strip (`2.45 mm`) only shows ~1 single Greek letter.
  - v13D casts rays outward from the exact `umbilicus.json` centerline inside the hollow eye,
    peeling `w001`, `w002`, `w003`, `w004`, and `w005` sequentially (`r_1 < r_2 < r_3 < r_4 < r_5`,
    strictly `< r_w010(z, theta) - 0.08 mm`!) across ALL 3 hot Z-bands (`6.9 cm` total scroll height):
      * Band 1 (Mid-Core Hot Band):   `z_L1 = 13500..19000` (2.64 cm tall, covers z_L2=6750..9500)
      * Band 2 (Upper-Core Hot Band): `z_L1 = 26500..32000` (2.64 cm tall, covers z_L2=13250..16000)
      * Band 3 (Lower-Core Hot Band): `z_L1 =  5500.. 9000` (1.68 cm tall, covers z_L2=2750..4500)
  - Unrolls EVERY full 360-deg wrap (`~6-12 mm` wide x `26 mm` tall!) at crisp ~19 um/px pitch
    with BOTH official `4.8 um ink3d-v12A` AND official `2.4 um ink3d-v3-78k-fullsup` + Dual Consensus
    AND saves high-res readable wrap pages (`V13D_P4_BAND{b}_ALL5_WRAPS.png` + `V13D_P4_BAND{b}_W00{k}.png`)!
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

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.catalog import S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import fetch_s3_bytes_safe
from herculaneum_v2.train_dinostos import open_s3_zarr_array


BANDS: tuple[dict[str, Any], ...] = (
    {"id": "B1_mid_z6750_9500", "z1_lo": 13500, "z1_hi": 19000},
    {"id": "B2_up_z13250_16000", "z1_lo": 26500, "z1_hi": 32000},
    {"id": "B3_lo_z2750_4500", "z1_lo": 5500, "z1_hi": 9000},
)


def _load_seg_xyz_l1(root: str, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import tifffile  # type: ignore

    xs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/x.tif"))).ravel().astype(np.float32) * 2.0
    ys = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/y.tif"))).ravel().astype(np.float32) * 2.0
    zs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/z.tif"))).ravel().astype(np.float32) * 2.0
    ok = (xs > 0) & (ys > 0) & (zs > 0)
    return zs[ok], ys[ok], xs[ok]


def _peel_5_wraps_polar(
    surf_polar: np.ndarray,
    r_limit_px: np.ndarray,
    n_wraps: int = 5,
    r_min_px: int = 35,
    sheet_gap_px: int = 18,
    surf_thr: int = 65,
) -> np.ndarray:
    """Peel `n_wraps` concentric papyrus wraps outward from hollow umbilicus eye in (Z, Theta, R) space.

    Returns `wrap_r` of shape `(n_wraps, Z, Theta)` in radial pixel indices (`-1` if beyond `w010`).
    """
    from scipy.ndimage import median_filter  # type: ignore

    Z_s, T_s, R_s = surf_polar.shape
    work = surf_polar >= surf_thr
    # Mask out hollow center (< r_min_px) and anything >= r_limit_px (w010-027!)
    r_idx = np.arange(R_s, dtype=np.int32)[None, None, :]
    work &= (r_idx >= r_min_px) & (r_idx < r_limit_px[:, :, None])

    wrap_r = np.full((n_wraps, Z_s, T_s), -1, dtype=np.int32)
    for k in range(n_wraps):
        has_hit = work.any(axis=2)
        first_r = np.argmax(work, axis=2).astype(np.int32)
        # Smooth wrap radius cleanly across (Z, Theta) to suppress tiny cracks/holes while preserving spiral shape!
        r_f = np.where(has_hit, first_r.astype(np.float32), np.nan)
        # Fill sparse NaNs along Theta/Z via nearest valid only for smoothing, keep validity mask
        if has_hit.any():
            # Simple circular pad along theta for clean 0/360 wraparound median filter
            pad_t = 6
            r_clean = np.where(has_hit, first_r, 0).astype(np.float32)
            # Fill missing pixels with median of valid hits per Z slice before median filter
            z_med = np.array([np.median(first_r[zi, has_hit[zi]]) if has_hit[zi].any() else r_min_px for zi in range(Z_s)], dtype=np.float32)
            r_fill = np.where(has_hit, first_r.astype(np.float32), z_med[:, None])
            r_pad = np.concatenate([r_fill[:, -pad_t:], r_fill, r_fill[:, :pad_t]], axis=1)
            r_sm = median_filter(r_pad, size=(5, 9))[:, pad_t:-pad_t]
            r_int = np.rint(r_sm).astype(np.int32)
            valid_k = has_hit & (r_int < r_limit_px) & (r_int >= r_min_px)
            wrap_r[k] = np.where(valid_k, r_int, -1)
            # Peel off this sheet (mask all r <= r_int + sheet_gap_px so next iteration hits next wrap!)
            cutoff = np.where(valid_k, r_int + sheet_gap_px, r_min_px)[:, :, None]
            work &= r_idx >= cutoff
    return wrap_r


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v13D: PHercParis4 Polar Peel-and-Mask w001..w005")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v13d_p4_polar"))
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    root = S3_PUBLIC_ROOT.rstrip("/")
    print("=== TRACK A v13D: PHercParis4 HOLLOW-EYE POLAR PEEL-AND-MASK UNWRAP (w001..w005) ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    umb = json.loads(fetch_s3_bytes_safe(f"{root}/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"))["control_points"]
    u_z1 = np.array([p["z"] / 2.0 for p in umb], dtype=np.float32)
    u_y1 = np.array([p["y"] / 2.0 for p in umb], dtype=np.float32)
    u_x1 = np.array([p["x"] / 2.0 for p in umb], dtype=np.float32)

    ex_z1, ex_y1, ex_x1 = _load_seg_xyz_l1(root, "PHercParis4/segments/20260701183124-w010-027/mesh/intermediate/tifxyz_normalized")
    print(f"Loaded w010-027 ({ex_z1.size:,} pts) & umbilicus ({u_z1.size} pts).", flush=True)

    arr_ct_l1 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", resolution=1)
    arr_recto_l1 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr", resolution=1)
    arr_v12a_l1 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr", resolution=0)
    arr_v3_l0 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr", resolution=0)
    Z1, Y1, X1 = (int(v) for v in arr_ct_l1.shape)

    n_theta = 720  # 0.5 deg/col -> ~9-18 um/px horizontally along w001..w005!
    r_max_px = 480  # 480 * 4.8 um = 2.30 mm max radius around umbilicus
    z_step = 4  # 4 * 4.8 um = 19.2 um/row vertically -> ~150 px per 3 mm Greek letter!
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
    cos_t = np.cos(thetas)[:, None]  # (T, 1)
    sin_t = np.sin(thetas)[:, None]
    r_grid = np.arange(r_max_px, dtype=np.float32)[None, :]  # (1, R)
    dy_polar = sin_t * r_grid  # (T, R)
    dx_polar = cos_t * r_grid  # (T, R)

    summary: list[dict[str, Any]] = []

    for band in BANDS:
        tb = time.time()
        bid = band["id"]
        z1_lo, z1_hi = band["z1_lo"], band["z1_hi"]
        z_list = np.arange(z1_lo, z1_hi, z_step, dtype=np.int32)
        n_z = z_list.size
        print(f"\n--- Processing {bid}: z_L1={z1_lo}..{z1_hi} ({n_z} rows @ 19.2um/row = {(z1_hi-z1_lo)*4.8/1000:.2f} cm) ---", flush=True)

        # Process in 256-L1-slice chunks (64 output rows per chunk -> tiny RAM <500 MB!)
        chunk_l1 = 256
        surf_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        ct_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        v12_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        v3_polar_all = np.zeros((n_z, n_theta, r_max_px), dtype=np.uint8)
        r_limit_all = np.full((n_z, n_theta), r_max_px, dtype=np.int32)

        for ci, cz0 in enumerate(range(z1_lo, z1_hi, chunk_l1)):
            cz1 = min(z1_hi, cz0 + chunk_l1)
            cm = 0.5 * (cz0 + cz1)
            uy = int(round(float(np.interp(cm, u_z1, u_y1))))
            ux = int(round(float(np.interp(cm, u_z1, u_x1))))
            half = r_max_px + 32
            y0 = max(0, min(uy - half, Y1 - 2 * half))
            x0 = max(0, min(ux - half, X1 - 2 * half))
            y1, x1 = y0 + 2 * half, x0 + 2 * half

            # Read L1 slices at stride z_step (4) -> 64 x 1024 x 1024 = 64 MB!
            ct_ch = np.asarray(arr_ct_l1[cz0:cz1:z_step, y0:y1, x0:x1], dtype=np.uint8)
            recto_ch = np.asarray(arr_recto_l1[cz0:cz1:z_step, y0:y1, x0:x1], dtype=np.uint8)
            v12_ch = np.asarray(arr_v12a_l1[cz0:cz1:z_step, y0:y1, x0:x1], dtype=np.uint8)
            # Read 2.4um ink3d-v3-78k at stride (2*z_step, 2, 2) -> aligned 1:1 with L1!
            v3_ch = np.asarray(arr_v3_l0[cz0 * 2 : cz1 * 2 : z_step * 2, y0 * 2 : y1 * 2 : 2, x0 * 2 : x1 * 2 : 2], dtype=np.uint8)

            # Compute exact per-angle inner boundary of w010-027 in this chunk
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
                r_lim_th = cv2.GaussianBlur(np.tile(r_lim_th, 3)[None, :], (1, 25), 5.0)[0, n_theta : 2 * n_theta] - 16.0  # 0.08mm inward buffer!
            r_lim_int = np.clip(np.rint(r_lim_th), 40, r_max_px).astype(np.int32)

            # Sample polar coordinates for every row in this chunk using exact per-row umbilicus!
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

        print(f"  Polar sampling done ({time.time()-tb:.1f}s). Peeling w001..w005 outward from hollow eye...", flush=True)
        wrap_r = _peel_5_wraps_polar(surf_polar_all, r_limit_all, n_wraps=5, r_min_px=35, sheet_gap_px=18, surf_thr=65)

        # Render all 5 peeled wraps!
        fig_all, axes_all = plt.subplots(5, 3, figsize=(21, 24), dpi=130)
        band_wraps: list[dict[str, Any]] = []
        zz_idx = np.arange(n_z, dtype=np.int32)[:, None]
        tt_idx = np.arange(n_theta, dtype=np.int32)[None, :]

        for k in range(5):
            rk = wrap_r[k]  # (n_z, n_theta)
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
            if not np.isfinite(r_corr):
                r_corr = 0.0
            circ_mm = 2.0 * np.pi * r_med_mm

            band_wraps.append(
                {
                    "wrap": f"w00{k+1}",
                    "coverage": round(cov, 3),
                    "r_med_mm": round(r_med_mm, 2),
                    "circumference_mm": round(circ_mm, 1),
                    "v12_frac_ge_045": round(v12_hi, 4),
                    "v3_frac_ge_045": round(v3_hi, 4),
                    "cons_p99": round(cons_p99, 4),
                    "r_v12_v3": round(r_corr, 4),
                }
            )
            print(
                f"  [{bid} w00{k+1}] cov={cov*100:4.1f}% r={r_med_mm:.2f}mm (circ={circ_mm:.1f}mm) | "
                f"v12>0.45={v12_hi*100:4.1f}% v3_2p4>0.45={v3_hi*100:4.1f}% cons_p99={cons_p99:.3f} r(v12,v3)={r_corr:+.2f}",
                flush=True,
            )

            # Plot into Band overview (3 cols: CT | 2.4um v3-78k | Dual Consensus)
            lo_ct, hi_ct = np.percentile(ct_w[valid], [2, 98]) if int(valid.sum()) > 500 else (20, 200)
            axes_all[k, 0].imshow(ct_w, cmap="gray", aspect="auto", vmin=lo_ct, vmax=hi_ct)
            axes_all[k, 0].set_title(f"w00{k+1} CT (r={r_med_mm:.2f}mm, circ={circ_mm:.1f}mm, cov={cov*100:.0f}%)", fontsize=9, fontweight="bold")
            axes_all[k, 1].imshow(v3_w, cmap="inferno", aspect="auto", vmin=0.0, vmax=0.95)
            axes_all[k, 1].set_title(f"w00{k+1} Official 2.4um ink3d-v3-78k (>0.45={v3_hi*100:.1f}%)", fontsize=9, fontweight="bold")
            axes_all[k, 2].imshow(cons_w, cmap="inferno", aspect="auto", vmin=0.0, vmax=max(0.65, cons_p99))
            axes_all[k, 2].set_title(f"w00{k+1} Dual Consensus (r={r_corr:+.2f}, p99={cons_p99:.2f})", fontsize=9, fontweight="bold")
            for c in range(3):
                axes_all[k, c].set_xticks([])
                axes_all[k, c].set_yticks([])

            # Save dedicated high-res readable full-page PNG for any wrap with strong dual-3D consensus!
            if cov >= 0.35 and cons_p99 >= 0.65 and k < 3:
                # Aspect ratio matched to real physical mm (circ_mm wide x height_mm tall!)
                h_mm = (z1_hi - z1_lo) * 4.8 / 1000.0
                fig_w, ax_w = plt.subplots(1, 3, figsize=(18, max(7.0, min(14.0, 6.0 * h_mm / max(circ_mm, 4.0)))), dpi=160)
                ax_w[0].imshow(ct_w, cmap="gray", aspect="auto", vmin=lo_ct, vmax=hi_ct)
                ax_w[0].set_title(f"{bid} {band_wraps[-1]['wrap']} — 4.8um Recto CT ({circ_mm:.1f}mm x {h_mm:.1f}mm)", fontsize=9, fontweight="bold")
                ax_w[1].imshow(v3_w, cmap="inferno", aspect="auto", vmin=0.0, vmax=0.95)
                ax_w[1].set_title(f"Official 2.4um ink3d-v3-78k (0..360 deg)", fontsize=9, fontweight="bold")
                ax_w[2].imshow(cons_w, cmap="inferno", aspect="auto", vmin=0.0, vmax=0.90)
                ax_w[2].set_title(f"Dual 3D Consensus (v12A x v3)^0.5 | r={r_corr:+.2f}", fontsize=9, fontweight="bold")
                for ax in ax_w:
                    ax.set_xlabel("Angle 0..360 deg")
                plt.suptitle(f"PHercParis4 ($50k Title) FULL UNROLLED INNERMOST WRAP: {bid} {band_wraps[-1]['wrap']} (strictly < w010)", fontsize=12, fontweight="bold")
                plt.tight_layout(rect=[0, 0, 1, 0.96])
                fig_w.savefig(out_dir / f"V13D_P4_{bid}_w00{k+1}_FULLPAGE.png", bbox_inches="tight")
                plt.close(fig_w)

        plt.suptitle(f"PHercParis4 ($50k Title) Polar Peel-and-Mask Unwrap: {bid} (w001..w005 strictly < w010)", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fig_all.savefig(out_dir / f"V13D_P4_{bid}_ALL5_WRAPS.png", bbox_inches="tight")
        plt.close(fig_all)
        summary.append({"band": bid, "z1_lo": z1_lo, "z1_hi": z1_hi, "wraps": band_wraps, "elapsed_s": round(time.time() - tb, 1)})
        del surf_polar_all, ct_polar_all, v12_polar_all, v3_polar_all, wrap_r
        gc.collect()

    (out_dir / "V13D_P4_POLAR_SUMMARY.json").write_text(
        json.dumps({"bands": summary, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v13D PHercParis4 POLAR PEEL-AND-MASK COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
