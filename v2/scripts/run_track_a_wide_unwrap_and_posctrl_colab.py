"""Track A v3: Glass-Smooth 2D-Coupled Wide Unwrapping (~4.8 x 7.2 mm) on Top PHerc0125 Hotspots.

Upgrades Track A v2 based on visual inspection of PHerc0125_s3 (score=129.8, asym=0.281) and
PHerc0125_s2 (score=119.4, trio_p995=0.564):
  1. Eliminates Z-scanline seams via 2D-coupled surface propagation (every point v along row u
     propagates smoothly from row u-1 along its local lasagna normal + 2D Gaussian regularization).
  2. Doubles physical field-of-view to 512 x 768 voxels (~4.8 mm x 7.2 mm, big enough to reveal
     entire multi-letter Greek words rather than a single character!).
  3. Separates Recto vs Verso faces explicitly (renders -3 vox, 0 vox, and +3 vox normal offsets
     side-by-side instead of max-pooling them, so genuine one-sided Greek strokes stand out cleanly!).
  4. Scans our top 3 PHerc0125 hotspot seeds PLUS +/-16 voxel neighboring wraps (6 wide sheets total)
     strictly below Gate 1 `reserved_z_start = 13893`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.catalog import FRONTIER_MODELS, TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array

SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from run_phase4d_plinius_dino9p6_colab import PliniusDino9p6Model  # type: ignore
from run_track_a_lasagna_unwrap_hunt_colab import _ensure_hf_file, _eval_cross_arch_plinius_on_sheet  # type: ignore


def _trace_smooth_2d_sheet(
    cos_l1: np.ndarray,
    nx_l2: np.ndarray,
    ny_l2: np.ndarray,
    ct_slab: np.ndarray,
    *,
    seed_zyx_local: tuple[int, int, int],
    u_len: int = 448,
    v_len: int = 640,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D-coupled glass-smooth single-sheet tracer using lasagna cos + (nx, ny) normals."""
    from scipy.ndimage import gaussian_filter, map_coordinates  # type: ignore

    D, H, W = ct_slab.shape
    cos_f = gaussian_filter(cos_l1.astype(np.float32), sigma=(1.0, 0.8, 0.8))
    nx_f = gaussian_filter((nx_l2.astype(np.float32) - 127.5) / 127.5, sigma=0.8)
    ny_f = gaussian_filter((ny_l2.astype(np.float32) - 127.5) / 127.5, sigma=0.8)

    def _sample_normal_vec(z: float, ys: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zc = np.full_like(ys, np.clip(z / 4.0, 0.0, nx_f.shape[0] - 1.0))
        yc = np.clip(ys / 4.0, 0.0, nx_f.shape[1] - 1.0)
        xc = np.clip(xs / 4.0, 0.0, nx_f.shape[2] - 1.0)
        coords = np.stack([zc, yc, xc], axis=0)
        nxv = map_coordinates(nx_f, coords, order=1, mode="nearest")
        nyv = map_coordinates(ny_f, coords, order=1, mode="nearest")
        nrm = np.hypot(nxv, nyv)
        bad = nrm < 1e-3
        nxv = np.where(bad, 1.0, nxv / np.maximum(nrm, 1e-6))
        nyv = np.where(bad, 0.0, nyv / np.maximum(nrm, 1e-6))
        return nyv.astype(np.float32), nxv.astype(np.float32)

    def _snap_curve_to_cos_peak(
        z: float, ys: np.ndarray, xs: np.ndarray, nys: np.ndarray, nxs: np.ndarray, search_r: float = 3.0
    ) -> tuple[np.ndarray, np.ndarray]:
        offs = np.linspace(-search_r, search_r, 9, dtype=np.float32)
        iz = np.clip(z / 2.0, 0.0, cos_f.shape[0] - 1.0)
        best_val = np.full_like(ys, -1e9)
        best_y = ys.copy()
        best_x = xs.copy()
        for o in offs:
            yy = np.clip(ys + float(o) * nys, 16.0, H - 17.0)
            xx = np.clip(xs + float(o) * nxs, 16.0, W - 17.0)
            coords = np.stack(
                [
                    np.full_like(yy, iz),
                    np.clip(yy / 2.0, 0.0, cos_f.shape[1] - 1.0),
                    np.clip(xx / 2.0, 0.0, cos_f.shape[2] - 1.0),
                ],
                axis=0,
            )
            vals = map_coordinates(cos_f, coords, order=1, mode="nearest")
            better = vals > best_val
            best_val = np.where(better, vals, best_val)
            best_y = np.where(better, yy, best_y)
            best_x = np.where(better, xx, best_x)
        # Smooth along v so individual voxels never jump to an adjacent sheet!
        best_y = gaussian_filter(best_y, sigma=2.5)
        best_x = gaussian_filter(best_x, sigma=2.5)
        return best_y.astype(np.float32), best_x.astype(np.float32)

    sz, sy, sx = seed_zyx_local
    u_start = max(16, min(sz - u_len // 2, D - u_len - 16))
    u_mid = u_len // 2
    z_mid = float(u_start + u_mid)
    half_v = v_len // 2

    # 1. Trace center curve cleanly in XY at z_mid
    ny0, nx0 = _sample_normal_vec(z_mid, np.array([float(sy)]), np.array([float(sx)]))
    y0, x0 = _snap_curve_to_cos_peak(z_mid, np.array([float(sy)]), np.array([float(sx)]), ny0, nx0, search_r=4.0)
    cy, cx, cny, cnx = float(y0[0]), float(x0[0]), float(ny0[0]), float(nx0[0])

    pts_fwd, nrm_fwd = [(cy, cx)], [(cny, cnx)]
    for _ in range(half_v):
        ty, tx = cnx, -cny
        ny_a, nx_a = _sample_normal_vec(z_mid, np.array([cy + ty]), np.array([cx + tx]))
        ny_n, nx_n = float(ny_a[0]), float(nx_a[0])
        if ny_n * cny + nx_n * cnx < 0:
            ny_n, nx_n = -ny_n, -nx_n
        y_a, x_a = _snap_curve_to_cos_peak(z_mid, np.array([cy + ty]), np.array([cx + tx]), np.array([ny_n]), np.array([nx_n]), search_r=2.5)
        cy, cx = float(np.clip(y_a[0], 20.0, H - 21.0)), float(np.clip(x_a[0], 20.0, W - 21.0))
        cny, cnx = ny_n, nx_n
        pts_fwd.append((cy, cx))
        nrm_fwd.append((cny, cnx))

    cy, cx, cny, cnx = float(y0[0]), float(x0[0]), float(ny0[0]), float(nx0[0])
    pts_bwd, nrm_bwd = [], []
    for _ in range(half_v - 1):
        ty, tx = -cnx, cny
        ny_a, nx_a = _sample_normal_vec(z_mid, np.array([cy + ty]), np.array([cx + tx]))
        ny_n, nx_n = float(ny_a[0]), float(nx_a[0])
        if ny_n * cny + nx_n * cnx < 0:
            ny_n, nx_n = -ny_n, -nx_n
        y_a, x_a = _snap_curve_to_cos_peak(z_mid, np.array([cy + ty]), np.array([cx + tx]), np.array([ny_n]), np.array([nx_n]), search_r=2.5)
        cy, cx = float(np.clip(y_a[0], 20.0, H - 21.0)), float(np.clip(x_a[0], 20.0, W - 21.0))
        cny, cnx = ny_n, nx_n
        pts_bwd.append((cy, cx))
        nrm_bwd.append((cny, cnx))

    pts_bwd.reverse()
    nrm_bwd.reverse()
    mid_pts = np.asarray(pts_bwd + pts_fwd, dtype=np.float32)
    mid_nrm = np.asarray(nrm_bwd + nrm_fwd, dtype=np.float32)

    surf_zyx = np.zeros((u_len, v_len, 3), dtype=np.float32)
    surf_nrm = np.zeros((u_len, v_len, 2), dtype=np.float32)
    surf_zyx[u_mid, :, 0] = z_mid
    surf_zyx[u_mid, :, 1:] = mid_pts
    surf_nrm[u_mid] = mid_nrm

    # 2. Propagate ENTIRE curve smoothly upward and downward in Z (ZERO scanline seams!)
    for direction, rng_u in ((1, range(u_mid + 1, u_len)), (-1, range(u_mid - 1, -1, -1))):
        prev_y = mid_pts[:, 0].copy()
        prev_x = mid_pts[:, 1].copy()
        prev_ny = mid_nrm[:, 0].copy()
        prev_nx = mid_nrm[:, 1].copy()
        for ui in rng_u:
            zf = float(u_start + ui)
            ny_u, nx_u = _sample_normal_vec(zf, prev_y, prev_x)
            # Align every point's normal sign consistently with previous row
            flip = (ny_u * prev_ny + nx_u * prev_nx) < 0
            ny_u = np.where(flip, -ny_u, ny_u)
            nx_u = np.where(flip, -nx_u, nx_u)
            cur_y, cur_x = _snap_curve_to_cos_peak(zf, prev_y, prev_x, ny_u, nx_u, search_r=2.0)
            surf_zyx[ui, :, 0] = zf
            surf_zyx[ui, :, 1] = cur_y
            surf_zyx[ui, :, 2] = cur_x
            surf_nrm[ui, :, 0] = ny_u
            surf_nrm[ui, :, 1] = nx_u
            prev_y, prev_x, prev_ny, prev_nx = cur_y, cur_x, ny_u, nx_u

    # Final mild 2D surface smoothing so CT fiber texture renders glass-smooth
    surf_zyx[:, :, 1] = gaussian_filter(surf_zyx[:, :, 1], sigma=(1.5, 1.5))
    surf_zyx[:, :, 2] = gaussian_filter(surf_zyx[:, :, 2], sigma=(1.5, 1.5))
    surf_nrm[:, :, 0] = gaussian_filter(surf_nrm[:, :, 0], sigma=(1.5, 1.5))
    surf_nrm[:, :, 1] = gaussian_filter(surf_nrm[:, :, 1], sigma=(1.5, 1.5))
    n_len = np.maximum(np.hypot(surf_nrm[:, :, 0], surf_nrm[:, :, 1]), 1e-6)
    surf_nrm[:, :, 0] /= n_len
    surf_nrm[:, :, 1] /= n_len

    # Trilinearly sample glass-smooth unwrapped papyrus CT fiber image
    ct_sheet = np.zeros((u_len, v_len), dtype=np.float32)
    for dn in (-1.0, 0.0, 1.0):
        coords = np.stack(
            [
                np.clip(surf_zyx[:, :, 0], 0.0, D - 1.0),
                np.clip(surf_zyx[:, :, 1] + dn * surf_nrm[:, :, 0], 0.0, H - 1.0),
                np.clip(surf_zyx[:, :, 2] + dn * surf_nrm[:, :, 1], 0.0, W - 1.0),
            ],
            axis=0,
        )
        ct_sheet += map_coordinates(ct_slab, coords, order=1, mode="nearest", output=np.float32) / 3.0

    return surf_zyx, surf_nrm, ct_sheet


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "plinius_wide_unwrap_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v3: GLASS-SMOOTH WIDE UNWRAP (4.2x6.0mm) ON TOP PHerc0125 HOTSPOTS | GPU={profile.tier} ===")

    stos_ckpt = _ensure_hf_file("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_file("dinovol_9p6um", ckpt_dir)
    p_dino = drive_root / "track_b" / "phase4d_plinius_dino9p6" / "Plinius-DINO-9p6um-v1" / "best.pt"
    p_v2 = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    loaded_d = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True)
    m_dino = PliniusDino9p6Model(loaded_d, unfreeze_last_blocks=2).to(device)
    m_dino.load_state_dict(torch.load(p_dino, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    m_dino.eval()

    sm = load_stos_model_module("/content/villa")
    sb2, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ck_v2 = torch.load(p_v2, map_location="cpu", weights_only=False)
    m_v2 = PliniusV2Model(sb2, skip_channels=int(ck_v2.get("skip_channels", 24))).to(device)
    m_v2.load_state_dict(ck_v2["plinius_v2_state"], strict=True)
    m_v2.eval()

    m_p3b, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_p3b.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    m_p3b.eval()

    tgt = {t.scroll: t for t in TARGET_SCROLLS}["PHerc0125"]
    assets = fetch_live_scroll_assets("PHerc0125", tgt.volume_id)
    vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
    las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")

    arr_ct = open_s3_zarr_array(vol_url, resolution=0)
    arr_cos = open_s3_zarr_array(f"{las_base}/PHerc0125_cos.ome.zarr", resolution=1)
    arr_nx = open_s3_zarr_array(f"{las_base}/PHerc0125_nx.ome.zarr", resolution=2)
    arr_ny = open_s3_zarr_array(f"{las_base}/PHerc0125_ny.ome.zarr", resolution=2)
    Z, Y, X = (int(v) for v in arr_ct.shape)

    guard = LeakageGuard()
    # Top 3 PHerc0125 hotspot seeds from Track A v2 + neighboring wraps (+/-18 vox along local normal)
    seeds = [
        ("PHerc0125_s3_main", (11828, 4132, 4316), 0.0),
        ("PHerc0125_s3_wrap_plus", (11828, 4132, 4316), 18.0),
        ("PHerc0125_s3_wrap_minus", (11828, 4132, 4316), -18.0),
        ("PHerc0125_s2_main", (9744, 4748, 3632), 0.0),
        ("PHerc0125_s2_wrap_plus", (9744, 4748, 3632), 18.0),
        ("PHerc0125_s1_main", (7244, 3680, 4456), 0.0),
    ]

    slab_D, slab_H, slab_W = 512, 768, 768
    records: list[dict[str, Any]] = []
    import matplotlib.pyplot as plt  # type: ignore

    for tag, (sz, sy, sx), wrap_shift in seeds:
        z0 = ((max(64, min(sz - slab_D // 2, tgt.reserved_z_start - slab_D - 512))) // 4) * 4
        y0 = ((max(64, min(sy - slab_H // 2, Y - slab_H - 64))) // 4) * 4
        x0 = ((max(64, min(sx - slab_W // 2, X - slab_W - 64))) // 4) * 4
        bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
        guard.assert_training_bbox_allowed("PHerc0125", bbox, volume_id=tgt.volume_id)

        ts = time.time()
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
        nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
        ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

        loc_z, loc_y, loc_x = sz - z0, sy - y0, sx - x0
        if wrap_shift != 0.0:
            nx0 = (float(nx_l2[loc_z // 4, loc_y // 4, loc_x // 4]) - 127.5) / 127.5
            ny0 = (float(ny_l2[loc_z // 4, loc_y // 4, loc_x // 4]) - 127.5) / 127.5
            nrm0 = max(1e-3, float(np.hypot(nx0, ny0)))
            loc_y = int(np.clip(round(loc_y + wrap_shift * (ny0 / nrm0)), 64, slab_H - 65))
            loc_x = int(np.clip(round(loc_x + wrap_shift * (nx0 / nrm0)), 64, slab_W - 65))

        surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
            cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=(loc_z, loc_y, loc_x), u_len=448, v_len=640
        )
        preds = _eval_cross_arch_plinius_on_sheet(
            ct_slab, surf_zyx, surf_nrm, tgt.pixel_size_um, m_dino, m_v2, m_p3b, sm,
            device=device, amp_dtype=amp_dtype, normal_offsets=(-3.0, 0.0, 3.0)
        )

        ct_ds = ct_sheet[::2, ::2]
        pap = ct_ds >= 65.0
        p_neg = np.where(pap, preds["trio_neg3"], 0.0)
        p_mid = np.where(pap, preds["trio_0"], 0.0)
        p_pos = np.where(pap, preds["trio_pos3"], 0.0)
        p_dino = np.where(pap, preds["dino_prob"], 0.0)

        # Pick stronger face cleanly (recto vs verso!)
        s_neg = float(np.quantile(p_neg[pap], 0.995)) if np.any(pap) else 0.0
        s_mid = float(np.quantile(p_mid[pap], 0.995)) if np.any(pap) else 0.0
        s_pos = float(np.quantile(p_pos[pap], 0.995)) if np.any(pap) else 0.0
        best_face_name, best_face_map = max([("face_-3", p_neg), ("face_0", p_mid), ("face_+3", p_pos)], key=lambda kv: float(np.quantile(kv[1][pap], 0.995)) if np.any(pap) else 0.0)

        rec = {
            "tag": tag,
            "seed_zyx": [z0 + loc_z, y0 + loc_y, x0 + loc_x],
            "papyrus_frac": round(float(pap.mean()), 3),
            "p995_neg3": round(s_neg, 4),
            "p995_mid0": round(s_mid, 4),
            "p995_pos3": round(s_pos, 4),
            "best_face": best_face_name,
            "best_face_p995": round(max(s_neg, s_mid, s_pos), 4),
            "best_face_frac_ge_04": round(float((best_face_map >= 0.40).sum() / max(1, int(pap.sum()))), 5),
            "dino_p995": round(float(np.quantile(p_dino[pap], 0.995)) if np.any(pap) else 0.0, 4),
            "elapsed_s": round(time.time() - ts, 1),
        }
        records.append(rec)
        print(
            f"  [{tag:24s}] pap={rec['papyrus_frac']:.2f} | faces (-3/0/+3)=({s_neg:.3f}/{s_mid:.3f}/{s_pos:.3f}) | "
            f"best={best_face_name} (>=0.4={100*rec['best_face_frac_ge_04']:.2f}%) | dino={rec['dino_p995']:.3f} | {rec['elapsed_s']}s"
        )

        # Render 5-panel high-resolution diagnostic showing CT + Face -3 + Face 0 + Face +3 + Best Overlay!
        fig, axes = plt.subplots(1, 5, figsize=(25, 4.6), dpi=140)
        axes[0].imshow(ct_sheet, cmap="gray", vmin=55, vmax=200)
        axes[0].set_title(f"{tag}\nGlass-Smooth CT (~4.2x6.0 mm)")
        axes[1].imshow(p_neg, cmap="magma", vmin=0.0, vmax=0.75)
        axes[1].set_title(f"Face -3 vox (Trio)\np995={s_neg:.3f}")
        axes[2].imshow(p_mid, cmap="magma", vmin=0.0, vmax=0.75)
        axes[2].set_title(f"Face 0 vox (Trio)\np995={s_mid:.3f}")
        axes[3].imshow(p_pos, cmap="magma", vmin=0.0, vmax=0.75)
        axes[3].set_title(f"Face +3 vox (Trio)\np995={s_pos:.3f}")
        axes[4].imshow(ct_ds, cmap="gray", vmin=55, vmax=200)
        axes[4].imshow(np.ma.masked_where(best_face_map < 0.25, best_face_map), cmap="inferno", vmin=0.25, vmax=0.75, alpha=0.82)
        axes[4].set_title(f"Best Face ({best_face_name}) Overlay\n>=0.4: {100*rec['best_face_frac_ge_04']:.2f}%")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"WIDE_{tag}.png", bbox_inches="tight")
        plt.close(fig)

    out_json = out_dir / "TRACK_A_WIDE_V3_SUMMARY.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "sheets": records}, indent=2), encoding="utf-8")
    print(f"Saved: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
