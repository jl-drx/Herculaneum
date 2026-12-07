"""Track A v10 — STRIKE 2 ($50,000 PHerc. Paris. 4 Title Prize): Unsegmented Innermost Core + 1.129 um & 137 keV Hunt!

Targets the private $50,000 PHerc. Paris. 4's Title Prize (any published Scroll 1 scan allowed,
including 2.4 um and 1.129 um; 100% private until officially announced):
  - Explicitly EXCLUDES already-segmented body wraps (`w010-027` and `5753_-7`) so ZERO compute
    is wasted on previously read body columns!
  - Part A (~2.5 min): 8 volumetric `Plinius-3D-v6.1` + high-Z excess probes right through the
    central umbilicus spiral eye of the stitched `1.129 um / 78 keV` inner-core scan (`20260608103018`,
    L3 = 9.032 um).
  - Part B (~1.5 min): 6 volumetric `Plinius-3D-v6.1` + high-Z dual-energy anomaly probes tiling
    the targeted `2.400 um / 137 keV` core sub-scan (`20260323153942`, L2 = 9.60 um — ideal if the
    missing Title uses a slightly different / higher-Z / metallic ink!).
  - Part C (~6 min): Strictly unsegmented `w000..w009` innermost wraps around the official 146-point
    umbilicus (`20260411134726` 2.4 um 78 keV + `surface-m7-L2` sub-voxel tracer), evaluated across
    ALL 4 modalities: `Plinius-3D-v6.1` x `Reader-V4` x `Argus-V3` x `High-Z CT Anomaly` + VC3D `tifxyz`!
"""
from __future__ import annotations

import gc
import io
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
    compute_high_z_anomaly_sheet,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import PliniusV6Engine, _ensure_hf_ckpt, _resolve_v6_member_paths, infer_plinius_volume  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_phase8c_plinius_v6_native_colab import PliniusG256V6Model, _ensure_dinovol_refactor_repo  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore


def _ct_high_z_excess_3d(raw_u8: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute local bright-attenuation excess (ct - local smooth papyrus) to catch non-carbon/metallic ink."""
    from scipy.ndimage import gaussian_filter  # type: ignore

    mid = raw_u8[raw_u8.shape[0] // 2 - 12 : raw_u8.shape[0] // 2 + 12].astype(np.float32)
    mip = mid.max(axis=0)
    bg = gaussian_filter(mid.mean(axis=0), sigma=18.0)
    pap = mip >= 45.0
    exc = np.where(pap, np.clip(mip - bg, 0.0, 180.0), 0.0)
    p999 = float(np.percentile(exc[pap], 99.9)) if int(pap.sum()) > 500 else 0.0
    return p999, exc.astype(np.float32)


def _load_seg_xyz(root: str, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import tifffile  # type: ignore

    xs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/x.tif"))).ravel()
    ys = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/y.tif"))).ravel()
    zs = tifffile.imread(io.BytesIO(fetch_s3_bytes_safe(f"{root}/{prefix}/z.tif"))).ravel()
    ok = (xs > 0) & (ys > 0) & (zs > 0)
    return zs[ok], ys[ok], xs[ok]


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    rel_v6 = drive_root / "releases" / "plinius_3d_v6_submission"
    out_dir = drive_root / "track_a" / "v10_phercparis4_true_title"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    root = S3_PUBLIC_ROOT.rstrip("/")
    print(f"=== TRACK A v10 STRIKE 2: PHercParis4 TRUE TITLE HUNT (1.129um + 137keV + Unsegmented w000..w009) | GPU={profile.tier} ===")

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    mp6, mf6 = _resolve_v6_member_paths(release_dir=rel_v6, hf_repo=None, drive_root=drive_root, ckpt_dir=ckpt_dir)
    engine = PliniusV6Engine(member_paths=mp6, manifest_data=mf6, ckpt_dir=ckpt_dir)
    D_box, H_box, W_box = 224, 336, 336

    # =========================================================================
    # PART A: PHercParis4 1.129 um / 78 keV Stitched Inner-Core Scan (L3 = 9.032 um)
    # =========================================================================
    print("\n--- PART A: PHercParis4 1.129 um / 78 keV Stitched Inner-Core Scan (L3=9.032 um) ---")
    arr_11 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260608103018-1.129um-0.2m-78keV-masked.zarr", resolution=3)
    Z1, Y1, X1 = (int(v) for v in arr_11.shape)
    print(f"Opened 1.129um L3 shape={(Z1, Y1, X1)}")
    sl1 = np.asarray(arr_11[Z1 // 2], dtype=np.uint8)
    ys1, xs1 = np.where(sl1 > 45)
    cy1, cx1 = (int(np.median(ys1)), int(np.median(xs1))) if ys1.size > 500 else (Y1 // 2, X1 // 2)
    print(f"1.129um core centroid: (y={cy1}, x={cx1})")

    probes_a = [
        ("A1_1p13_z20_ctr", int(Z1 * 0.20), cy1, cx1),
        ("A2_1p13_z40_ctr", int(Z1 * 0.40), cy1, cx1),
        ("A3_1p13_z60_ctr", int(Z1 * 0.60), cy1, cx1),
        ("A4_1p13_z80_ctr", int(Z1 * 0.80), cy1, cx1),
        ("A5_1p13_z35_eyeNW", int(Z1 * 0.35), cy1 - 350, cx1 - 350),
        ("A6_1p13_z50_eyeSE", int(Z1 * 0.50), cy1 + 350, cx1 + 250),
        ("A7_1p13_z65_eyeW", int(Z1 * 0.65), cy1, cx1 - 450),
        ("A8_1p13_z50_eyeN", int(Z1 * 0.50), cy1 - 450, cx1 + 150),
    ]
    recs_a: list[dict[str, Any]] = []
    fig, axes = plt.subplots(2, 4, figsize=(22, 11), dpi=135)
    for i, (lbl, pz, py, px) in enumerate(probes_a):
        ts = time.time()
        z0 = max(0, min(pz - D_box // 2, Z1 - D_box))
        y0 = max(0, min(py - H_box // 2, Y1 - H_box))
        x0 = max(0, min(px - W_box // 2, X1 - W_box))
        raw_box = np.asarray(arr_11[z0 : z0 + D_box, y0 : y0 + H_box, x0 : x0 + W_box], dtype=np.uint8)
        prob, _, _ = infer_plinius_volume(raw_box, mode="v6", spacing_um=9.032, output_stride=2, core_step=112, engine=engine)
        hz_p999, _ = _ct_high_z_excess_3d(raw_box)
        p999, p995, med = float(np.percentile(prob, 99.9)), float(np.percentile(prob, 99.5)), float(np.median(prob))
        f55 = float((prob >= 0.55).mean())
        rec = {"label": lbl, "bbox_l3": [z0, y0, x0, z0+D_box, y0+H_box, x0+W_box], "p999": round(p999, 4), "p995": round(p995, 4), "med": round(med, 4), "frac_ge_055": round(f55, 5), "high_z_exc_p999": round(hz_p999, 1), "elapsed_s": round(time.time()-ts, 1)}
        recs_a.append(rec)
        print(f"  [{lbl:18s}] v6.1 p999={p999:.3f} p995={p995:.3f} med={med:.3f} >0.55={f55*100:.2f}% | HighZ_exc={hz_p999:5.1f} | {rec['elapsed_s']:.1f}s")
        ax = axes[i // 4, i % 4]
        ax.imshow(raw_box[D_box // 2], cmap="gray", vmin=35, vmax=205)
        ov = cv2.resize(prob.max(axis=0), (W_box, H_box), interpolation=cv2.INTER_LINEAR)
        ax.imshow(np.ma.masked_where(ov < 0.25, ov), cmap="inferno", alpha=0.72, vmin=0.20, vmax=max(0.65, p999))
        ax.set_title(f"{lbl}\np999={p999:.2f} >0.55={f55*100:.2f}% HZ={hz_p999:.0f}", fontsize=9, fontweight="bold")
        ax.axis("off")
    plt.suptitle("PHercParis4 ($50k Title) PART A: 1.129 um / 78 keV Stitched Inner Core (L3=9.03 um)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "P4_PARTA_1P129UM_CORE_RECON.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # PART B: PHercParis4 2.400 um / 137 keV Dual-Energy High-Z Sub-Scan (L2 = 9.60 um)
    # =========================================================================
    print("\n--- PART B: PHercParis4 2.400 um / 137 keV High-Energy Title Sub-Scan (L2=9.60 um) ---")
    arr_137 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr", resolution=2)
    Z2, Y2, X2 = (int(v) for v in arr_137.shape)
    print(f"Opened 137keV L2 shape={(Z2, Y2, X2)}")
    probes_b = [
        ("B1_137k_z25_L", int(Z2 * 0.25), Y2 // 2, int(X2 * 0.36)),
        ("B2_137k_z25_R", int(Z2 * 0.25), Y2 // 2, int(X2 * 0.64)),
        ("B3_137k_z50_L", int(Z2 * 0.50), Y2 // 2, int(X2 * 0.36)),
        ("B4_137k_z50_R", int(Z2 * 0.50), Y2 // 2, int(X2 * 0.64)),
        ("B5_137k_z75_L", int(Z2 * 0.75), Y2 // 2, int(X2 * 0.36)),
        ("B6_137k_z75_R", int(Z2 * 0.75), Y2 // 2, int(X2 * 0.64)),
    ]
    recs_b: list[dict[str, Any]] = []
    fig, axes = plt.subplots(2, 6, figsize=(24, 9), dpi=135)
    for i, (lbl, pz, py, px) in enumerate(probes_b):
        ts = time.time()
        z0 = max(0, min(pz - D_box // 2, Z2 - D_box))
        y0 = max(0, min(py - H_box // 2, Y2 - H_box))
        x0 = max(0, min(px - W_box // 2, X2 - W_box))
        raw_box = np.asarray(arr_137[z0 : z0 + D_box, y0 : y0 + H_box, x0 : x0 + W_box], dtype=np.uint8)
        prob, _, _ = infer_plinius_volume(raw_box, mode="v6", spacing_um=9.60, output_stride=2, core_step=112, engine=engine)
        hz_p999, exc_map = _ct_high_z_excess_3d(raw_box)
        p999, p995, med = float(np.percentile(prob, 99.9)), float(np.percentile(prob, 99.5)), float(np.median(prob))
        f55 = float((prob >= 0.55).mean())
        rec = {"label": lbl, "bbox_l2": [z0, y0, x0, z0+D_box, y0+H_box, x0+W_box], "p999": round(p999, 4), "p995": round(p995, 4), "med": round(med, 4), "frac_ge_055": round(f55, 5), "high_z_exc_p999": round(hz_p999, 1), "elapsed_s": round(time.time()-ts, 1)}
        recs_b.append(rec)
        print(f"  [{lbl:16s}] v6.1 p999={p999:.3f} p995={p995:.3f} >0.55={f55*100:.2f}% | 137keV HighZ_exc={hz_p999:5.1f} | {rec['elapsed_s']:.1f}s")
        # Row 0: v6.1 carbon-ink overlay; Row 1: 137 keV High-Z excess map (metallic/non-carbon ink detector!)
        axes[0, i].imshow(raw_box[D_box // 2], cmap="gray", vmin=35, vmax=205)
        ov = cv2.resize(prob.max(axis=0), (W_box, H_box), interpolation=cv2.INTER_LINEAR)
        axes[0, i].imshow(np.ma.masked_where(ov < 0.25, ov), cmap="inferno", alpha=0.72, vmin=0.20, vmax=max(0.65, p999))
        axes[0, i].set_title(f"{lbl} v6.1\np999={p999:.2f} >0.55={f55*100:.2f}%", fontsize=8.5, fontweight="bold")
        axes[0, i].axis("off")

        axes[1, i].imshow(exc_map, cmap="viridis", vmin=0.0, vmax=max(40.0, hz_p999))
        axes[1, i].set_title(f"137keV High-Z Excess\np999={hz_p999:.1f}", fontsize=8.5, fontweight="bold")
        axes[1, i].axis("off")
    plt.suptitle("PHercParis4 ($50k Title) PART B: 2.4 um / 137 keV Sub-Scan — Carbon-Ink (top) vs High-Z Excess (bottom)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "P4_PARTB_137KEV_RECON.png", bbox_inches="tight")
    plt.close(fig)

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART C: Strictly Unsegmented Innermost Wraps w000..w009 (Excluding w010-027 & 5753_-7!)
    # =========================================================================
    print("\n--- PART C: Strictly Unsegmented w000..w009 Umbilicus-Eye Sub-Voxel Unwrap ---")
    umb = json.loads(fetch_s3_bytes_safe(f"{root}/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"))["control_points"]
    u_z = np.array([p["z"] / 4.0 for p in umb])
    u_y = np.array([p["y"] / 4.0 for p in umb])
    u_x = np.array([p["x"] / 4.0 for p in umb])

    # Load exclusion point clouds from w010-027 and 5753_-7 so we strictly stay INSIDE them!
    ex_z1, ex_y1, ex_x1 = _load_seg_xyz(root, "PHercParis4/segments/20260701183124-w010-027/mesh/intermediate/tifxyz_normalized")
    ex_z2, ex_y2, ex_x2 = _load_seg_xyz(root, "PHercParis4/segments/20260602204401-5753_-7/mesh/intermediate/tifxyz_normalized")
    ex_z = np.concatenate([ex_z1, ex_z2])
    ex_y = np.concatenate([ex_y1, ex_y2])
    ex_x = np.concatenate([ex_x1, ex_x2])
    print(f"Loaded {ex_z.size:,} existing inner-segment points (w010-027 + 5753_-7) for strict exclusion.")

    arr_78 = open_s3_zarr_array(f"{root}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", resolution=2)
    arr_s78 = open_s3_zarr_array(f"{root}/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr", resolution=0)
    Z78, Y78, X78 = (int(v) for v in arr_78.shape)

    # Load 2D readers + calibrated 3D v6.1 compact models
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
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
    recs_c: list[dict[str, Any]] = []

    for z_t in (5500, 9500, 13500):
        ts = time.time()
        uy = int(round(float(np.interp(z_t, u_z, u_y))))
        ux = int(round(float(np.interp(z_t, u_z, u_x))))
        z0 = max(0, min(z_t - slab_D // 2, Z78 - slab_D))
        y0 = max(0, min(uy - slab_H // 2, Y78 - slab_H))
        x0 = max(0, min(ux - slab_W // 2, X78 - slab_W))

        ct_slab = np.asarray(arr_78[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_s78[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)

        # Build strict exclusion mask on z_t slice from w010-027 & 5753_-7 (dilated 24 vox!)
        near = (np.abs(ex_z - z_t) <= 60.0) & (ex_y >= y0) & (ex_y < y0 + slab_H) & (ex_x >= x0) & (ex_x < x0 + slab_W)
        excl = np.zeros((slab_H, slab_W), dtype=np.uint8)
        if np.any(near):
            ey = np.clip((ex_y[near] - y0).astype(int), 0, slab_H - 1)
            ex = np.clip((ex_x[near] - x0).astype(int), 0, slab_W - 1)
            excl[ey, ex] = 255
            excl = cv2.dilate(excl, np.ones((41, 41), np.uint8))

        # Find strongest UNSEGMENTED surface-m7 ridge closest to umbilicus (r in 20..300 vox)!
        lz = z_t - z0
        ly_u, lx_u = uy - y0, ux - x0
        yy, xx = np.mgrid[0:slab_H, 0:slab_W]
        rad = np.hypot(yy - ly_u, xx - lx_u)
        cand = (surf_slab[lz] >= 90) & (ct_slab[lz] >= 55) & (excl == 0) & (rad >= 20.0) & (rad <= 320.0)
        if not np.any(cand):
            cand = (surf_slab[lz] >= 60) & (excl == 0) & (rad <= 380.0)
        if not np.any(cand):
            print(f"  [z_l2={z_t}] No unsegmented ridge inside r<=380 around umbilicus ({uy},{ux})!")
            continue
        # Pick the unsegmented ridge pixel CLOSEST to the umbilicus eye!
        score_r = np.where(cand, 400.0 - rad + 0.25 * surf_slab[lz].astype(np.float32), -1e9)
        sy_l, sx_l = np.unravel_index(int(np.argmax(score_r)), score_r.shape)
        r_seed_mm = float(rad[sy_l, sx_l]) * 9.6 / 1000.0
        print(f"  [w000_z{z_t}] Umbilicus=({uy},{ux}) | Unsegmented seed local=({lz},{sy_l},{sx_l}) r={r_seed_mm:.2f} mm from umbilicus!")

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(lz, int(sy_l), int(sx_l)), u_len=u_len, v_len=v_len
        )
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)
        hz_sheet = compute_high_z_anomaly_sheet(sv17)

        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_best, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_m, ct_sheet)
        a3_best, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_m, ct_sheet)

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
        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        p3d_p995 = float(np.percentile(p3d[pm], 99.5))
        r_34 = float(np.corrcoef(p3d[pm], r4_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        r_ra = float(np.corrcoef(r4_best[pm], a3_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_34): r_34 = 0.0
        if not np.isfinite(r_ra): r_ra = 0.0
        tri_map = np.cbrt(np.clip(p3d * r4_best * a3_best, 0.0, 1.0)) * flat_m.astype(np.float32)
        tri_p995 = float(np.percentile(tri_map[pm], 99.5))

        surf_world_l2 = surf_zyx.copy()
        surf_world_l2[:, :, 0] += float(z0); surf_world_l2[:, :, 1] += float(y0); surf_world_l2[:, :, 2] += float(x0)
        export_tifxyz_mesh(out_dir / f"tifxyz_w000_z{z_t}", surf_world_l2, voxel_size_um=9.60, scale=0.05, uuid=f"PHercParis4_w000_z{z_t}")

        # 6-panel proof INCLUDING Panel 6 = Direct High-Z CT Anomaly (different-ink detector!)
        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / 9.60))
        axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u_len - 50, "5 mm (9.60 um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"Unsegmented w000_z{z_t} (r={r_seed_mm:.2f}mm) | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}%", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-3D-v6.1 (dn={best_dn:+.1f}) | p995={p3d_p995:.3f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, r4_p995))
        axes[0, 2].set_title(f"2) Reader-V4 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.3f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, a3_p995))
        axes[1, 0].set_title(f"3) Argus-V3 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.3f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(tri_map, cmap="inferno", vmin=0.0, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f} r(R4,A3)={r_ra:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(hz_sheet, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[1, 2].set_title("4) High-Z / Different-Ink CT Surface Contrast", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"STRIKE 2 PART C: PHercParis4 Unsegmented Innermost Core w000..w009 — z_l2={z_t}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"P4_PARTC_W000_z{z_t}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        recs_c.append({"z_l2": z_t, "r_seed_mm": round(r_seed_mm, 2), "qa": qa, "v61_p995": round(p3d_p995, 4), "r4_p995": round(r4_p995, 4), "r4_pol": round(r4_pol, 4), "a3_p995": round(a3_p995, 4), "a3_pol": round(a3_pol, 4), "tri_p995": round(tri_p995, 4), "r_3d_r4": round(r_34, 4), "r_r4_a3": round(r_ra, 4), "png": png_p.name, "elapsed_s": round(time.time()-ts, 1)})
        print(f"  [PART C w000_z{z_t}] v6.1={p3d_p995:.3f} R4={r4_p995:.3f}(pol={r4_pol:+.2f}) A3={a3_p995:.3f}(pol={a3_pol:+.2f}) tri={tri_p995:.3f} | {recs_c[-1]['elapsed_s']:.1f}s")
        del ct_slab, surf_slab, sv17
        gc.collect()

    (out_dir / "V10_PHERCPARIS4_TRUE_TITLE_RESULTS.json").write_text(json.dumps({"part_a_1p129um": recs_a, "part_b_137kev": recs_b, "part_c_w000": recs_c, "elapsed_s": round(time.time()-t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== STRIKE 2 PHercParis4 TRUE TITLE HUNT COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===")


if __name__ == "__main__":
    main()
