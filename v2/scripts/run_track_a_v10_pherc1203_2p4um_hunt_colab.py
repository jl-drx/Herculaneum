"""Track A v10 — STRIKE 1 ($50,000 First Letters #1 Priority): PHerc1203 2.403 um / 77 keV Deep Ink Discovery!

Why PHerc1203 is our #1 First Letters unfair advantage:
  - Out of all 17 eligible First Letters scrolls (5 x $50k slots still open = $250k), PHerc1203
    is the ONLY scroll with a 2.403 um / 77 keV ultra-high-res scan (`20260319130212`,
    3.64 cm x 6.37 cm x 6.37 cm, 0 public segments, scanned the day after the eligible
    9.362 um / 113 keV scan in nearly identical orientation!).
  - At level-2 (9.612 um / 77 keV), `Plinius-3D-v6.1` operates in its certified 0.9313 AP /
    0.9334 AUC / 10.24% FPR@80R domain (0.9689 AP / 1.05% FPR@80R on unseen PHerc0009B)!
  - Stage 1 (~2.5 min on L4): Fast 3D volumetric `Plinius-3D-v6.1` sweep across 10 cleanest
    parallel-wrap zones auto-discovered from `surface-m7-L2` (`224x336x336` probes = 4 crops each!).
  - Stage 2 (~7 min on L4): Sub-voxel `surface-m7-L2` sheet unwrap (`896x1088` = ~0.90 cm^2) of
    the Top 4 volumetric ink hits, evaluated by `Plinius-3D-v6.1` x `Reader-V4` x `Argus-V3`
    PLUS a native `2.403 um` (level-0!) CT zoom-in patch right on the peak ink cluster +
    instant VC3D `tifxyz` mesh export!
  - 100% PRIVATE (Drive `/MyDrive/Herculaneum/v2/track_a/v10_pherc1203_2p4um/`).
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

from herculaneum_v2.catalog import S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import select_gpu_profile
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
    find_cleanest_wrap_seeds_m7,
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


def _pick_best_2d_dir(
    p_fwd: np.ndarray,
    p_rev: np.ndarray,
    flat_m: np.ndarray,
    ct_sheet: np.ndarray,
) -> tuple[np.ndarray, str, float, float]:
    pap = flat_m & (ct_sheet >= 55.0)
    if int(pap.sum()) < 200:
        pap = flat_m if int(flat_m.sum()) >= 200 else np.ones_like(flat_m, dtype=bool)
    pf995 = float(np.percentile(p_fwd[pap], 99.5))
    pr995 = float(np.percentile(p_rev[pap], 99.5))
    sf = pf995 - float(np.median(p_fwd[pap]))
    sr = pr995 - float(np.median(p_rev[pap]))
    if sr > sf:
        return p_rev, "rev", pr995, float(pr995 - pf995)
    return p_fwd, "fwd", pf995, float(pf995 - pr995)


def _eval_sheet_tiles_tight(
    ct_u8: np.ndarray,
    pts_uv3: np.ndarray,
    side: int,
    stride: int,
    forward_fn: Any,
) -> np.ndarray:
    """Fast tight-bbox tiled evaluation strictly over tiles actually intersecting the traced sheet."""
    U, V, _ = pts_uv3.shape
    D, H, W = ct_u8.shape
    flat_pts = pts_uv3.reshape(-1, 3)
    acc = np.zeros((flat_pts.shape[0],), dtype=np.float64)
    wt = np.zeros((flat_pts.shape[0],), dtype=np.float64)

    pmin = np.floor(flat_pts.min(axis=0)).astype(int)
    pmax = np.ceil(flat_pts.max(axis=0)).astype(int)

    def _starts_tight(lo: int, hi: int, lim: int) -> list[int]:
        s0 = max(0, min(lo - 16, lim - side))
        s_end = min(lim - side, max(s0, hi - side + 16))
        s = list(range(s0, s_end + 1, stride))
        if not s:
            s = [s0]
        if s[-1] < s_end:
            s.append(s_end)
        return sorted(set(s))

    m = 10.0
    for oz in _starts_tight(int(pmin[0]), int(pmax[0]), D):
        for oy in _starts_tight(int(pmin[1]), int(pmax[1]), H):
            for ox in _starts_tight(int(pmin[2]), int(pmax[2]), W):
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
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    rel_v6 = drive_root / "releases" / "plinius_3d_v6_submission"
    out_dir = drive_root / "track_a" / "v10_pherc1203_2p4um"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v10 STRIKE 1: PHerc1203 2.403 um / 77 keV DEEP INK HUNT | GPU={profile.tier} ===")

    root = S3_PUBLIC_ROOT.rstrip("/")
    vol_url = f"{root}/PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr"
    surf_url = f"{root}/PHerc1203/representations/predictions/surfaces/20260319130212-surface-20260413222639-surface-m7-L2-th0.2.zarr"
    arr_ct_l2 = open_s3_zarr_array(vol_url, resolution=2)
    arr_ct_l0 = open_s3_zarr_array(vol_url, resolution=0)
    arr_surf_l2 = open_s3_zarr_array(surf_url, resolution=0)  # L2 surface-m7 is 1:1 with CT level-2!
    Z, Y, X = (int(v) for v in arr_ct_l2.shape)
    sp_l2 = 9.612
    print(f"Opened PHerc1203 2.403um->L2 ({sp_l2} um) CT={arr_ct_l2.shape}, surface-m7={arr_surf_l2.shape}, L0={arr_ct_l0.shape}")

    # STAGE 1: Auto-discover 8 cleanest flat parallel-wrap seeds at mid-Z + 2 Z-offsets on #1 wrap = 10 probes!
    # Read 4x coarser multiscale level (16x faster & 16x less RAM: ~1.5s from S3!)
    z_mid = Z // 2
    print(f"Sampling mid-Z slice z_l2={z_mid} at 4x coarse multiscale (16x faster) to discover cleanest wraps...")
    arr_surf_ds = open_s3_zarr_array(surf_url, resolution=2)
    arr_ct_ds = open_s3_zarr_array(vol_url, resolution=4)
    z_ds = min(arr_surf_ds.shape[0] - 1, z_mid // 4)
    surf_mid = np.asarray(arr_surf_ds[z_ds], dtype=np.uint8)
    ct_mid = np.asarray(arr_ct_ds[min(arr_ct_ds.shape[0] - 1, z_mid // 4)], dtype=np.uint8)
    h_min, w_min = min(surf_mid.shape[0], ct_mid.shape[0]), min(surf_mid.shape[1], ct_mid.shape[1])
    seeds_ds = find_cleanest_wrap_seeds_m7(surf_mid[:h_min, :w_min], ct_mid[:h_min, :w_min], n_seeds=8, min_sep=135, border=110)
    seeds_yx = [(sy * 4, sx * 4, sc) for sy, sx, sc in seeds_ds]
    del surf_mid, ct_mid
    gc.collect()
    print(f"Discovered {len(seeds_yx)} flat wrap seeds (L2 coords): {seeds_yx}")

    probes: list[tuple[str, int, int, int]] = []
    for i, (sy, sx, sc) in enumerate(seeds_yx, 1):
        probes.append((f"S{i:02d}_zmid_y{sy}_x{sx}", z_mid, sy, sx))
    if seeds_yx:
        sy0, sx0, _ = seeds_yx[0]
        probes.append((f"S09_z25_y{sy0}_x{sx0}", int(Z * 0.25), sy0, sx0))
        probes.append((f"S10_z75_y{sy0}_x{sx0}", int(Z * 0.75), sy0, sx0))

    # Load persistent Plinius-3D-v6.1 Engine once!
    mp6, mf6 = _resolve_v6_member_paths(release_dir=rel_v6, hf_repo=None, drive_root=drive_root, ckpt_dir=ckpt_dir)
    engine = PliniusV6Engine(member_paths=mp6, manifest_data=mf6, ckpt_dir=ckpt_dir)

    D_box, H_box, W_box = 224, 336, 336  # Only 4 crops per probe -> ~15s/probe on L4!
    probe_recs: list[dict[str, Any]] = []
    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    fig, axes = plt.subplots(2, 5, figsize=(24, 10), dpi=135)
    for idx_p, (label, pz, py, px) in enumerate(probes):
        ts = time.time()
        z0 = max(0, min(pz - D_box // 2, Z - D_box))
        y0 = max(0, min(py - H_box // 2, Y - H_box))
        x0 = max(0, min(px - W_box // 2, X - W_box))
        raw_box = np.asarray(arr_ct_l2[z0 : z0 + D_box, y0 : y0 + H_box, x0 : x0 + W_box], dtype=np.uint8)
        prob, _, _ = infer_plinius_volume(
            raw_box,
            mode="v6",
            spacing_um=sp_l2,
            output_stride=2,
            core_step=112,
            engine=engine,
        )
        p995 = float(np.percentile(prob, 99.5))
        p999 = float(np.percentile(prob, 99.9))
        med = float(np.median(prob))
        frac_45 = float((prob >= 0.45).mean())
        frac_60 = float((prob >= 0.60).mean())
        # Locate exact peak ink voxel inside probe (ignoring 12-vox border)
        inner = prob[6:-6, 6:-6, 6:-6]
        pk_flat = int(np.argmax(inner))
        pk_iz, pk_iy, pk_ix = np.unravel_index(pk_flat, inner.shape)
        peak_world_l2 = [int(z0 + (pk_iz + 6) * 2), int(y0 + (pk_iy + 6) * 2), int(x0 + (pk_ix + 6) * 2)]
        rank_score = float(p999 * 100.0 + frac_60 * 4000.0 + max(0.0, p995 - med) * 50.0)

        rec = {
            "label": label,
            "bbox_l2_zyx": [z0, y0, x0, z0 + D_box, y0 + H_box, x0 + W_box],
            "peak_world_l2": peak_world_l2,
            "p995": round(p995, 4),
            "p999": round(p999, 4),
            "med": round(med, 4),
            "frac_ge_045": round(frac_45, 5),
            "frac_ge_060": round(frac_60, 5),
            "rank_score": round(rank_score, 2),
            "elapsed_s": round(time.time() - ts, 1),
        }
        probe_recs.append(rec)
        print(f"  [PROBE {idx_p+1:2d}/10 {label:22s}] Score={rank_score:6.1f} | p999={p999:.3f} p995={p995:.3f} med={med:.3f} | >0.60={frac_60*100:.2f}% | peak={peak_world_l2} | {rec['elapsed_s']:.1f}s")

        ax = axes[idx_p // 5, idx_p % 5]
        ax.imshow(raw_box[D_box // 2], cmap="gray", vmin=35, vmax=210)
        ov = cv2.resize(prob.max(axis=0), (W_box, H_box), interpolation=cv2.INTER_LINEAR)
        ax.imshow(np.ma.masked_where(ov < 0.25, ov), cmap="inferno", alpha=0.72, vmin=0.20, vmax=max(0.65, p999))
        ax.set_title(f"{label}\np999={p999:.2f} p995={p995:.2f} >0.60={frac_60*100:.2f}%", fontsize=8.5, fontweight="bold")
        ax.axis("off")

    plt.suptitle("PHerc1203 (2.403 um / 77 keV -> L2 9.61 um) — Plinius-3D-v6.1 Pure-3D Volumetric Recon", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "PHERC1203_2P4UM_3D_RECON_V61.png", bbox_inches="tight")
    plt.close(fig)

    # Free PliniusV6Engine before Stage 2 (we reload compact 3-model Stage-2 evaluators cleanly after 2D Stage)
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: Sub-voxel `surface-m7-L2` Wide Sheet Unwrap of Top 4 Volumetric Ink Hits!
    probe_recs.sort(key=lambda r: r["rank_score"], reverse=True)
    top4 = probe_recs[:4]
    print(f"\n=== STAGE 2: SUB-VOXEL surface-m7-L2 UNWRAP OF TOP 4 PHerc1203 2.4um HITS ===")

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    # Also load compact calibrated Plinius-3D-v6.1 models (G256-160 + DINO-128 + HiRes-160)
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

    sp_t = torch.tensor([sp_l2], dtype=torch.float32, device=device)
    slab_D, slab_H, slab_W = 832, 960, 960
    u_len, v_len = 768, 896  # 7.38 x 8.61 mm = 0.64 cm^2 per sheet (fits standard 12.7 GB T4 RAM cleanly!)
    sheet_results: list[dict[str, Any]] = []

    for rank_i, prec in enumerate(top4, 1):
        ts = time.time()
        lbl = prec["label"]
        sz, sy, sx = prec["peak_world_l2"]
        z0 = max(0, min(sz - slab_D // 2, Z - slab_D))
        y0 = max(0, min(sy - slab_H // 2, Y - slab_H))
        x0 = max(0, min(sx - slab_W // 2, X - slab_W))

        ct_slab = np.asarray(arr_ct_l2[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_surf_l2[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)

        lz = int(np.clip(sz - z0, 48, slab_D - 49))
        ly = int(np.clip(sy - y0, 48, slab_H - 49))
        lx = int(np.clip(sx - x0, 48, slab_W - 49))

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
        )
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_best, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_m, ct_sheet)
        a3_best, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_m, ct_sheet)

        # Fast tight-bbox Plinius-3D-v6.1 on 3 normal faces (-2.0, 0.0, +2.0) at 2x UV subsample
        sub_zyx = surf_zyx[::2, ::2]
        sub_nrm = surf_nrm[::2, ::2]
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
                    cn = robust_normalize_ct_3d(cube)
                    return mg.forward_ink(torch.from_numpy(cn).unsqueeze(0).to(device), [torch.from_numpy(lp).to(device)]).float().cpu().numpy()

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
        opp_dn = -best_dn if best_dn != 0.0 else 2.0
        p3d = cv2.resize(face_probs[best_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)
        p3d_opp = cv2.resize(face_probs[opp_dn], (v_len, u_len), interpolation=cv2.INTER_LINEAR)

        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        p3d_p995 = float(np.percentile(p3d[pm], 99.5))
        p3d_med = float(np.median(p3d[pm]))
        p3d_pol = float(p3d_p995 - float(np.percentile(p3d_opp[pm], 99.5)))
        r_34 = float(np.corrcoef(p3d[pm], r4_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        r_ra = float(np.corrcoef(r4_best[pm], a3_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_34):
            r_34 = 0.0
        if not np.isfinite(r_ra):
            r_ra = 0.0
        tri_map = np.cbrt(np.clip(p3d * r4_best * a3_best, 0.0, 1.0)) * flat_m.astype(np.float32)
        tri_p995 = float(np.percentile(tri_map[pm], 99.5))
        tri_score = 100.0 * tri_p995 * (1.0 + max(0.0, r_34) + 0.5 * max(0.0, r_ra))

        # World coordinates at level-2 (9.612 um) -> export official VC3D tifxyz mesh!
        surf_world_l2 = surf_zyx.copy()
        surf_world_l2[:, :, 0] += float(z0)
        surf_world_l2[:, :, 1] += float(y0)
        surf_world_l2[:, :, 2] += float(x0)
        mesh_dir = export_tifxyz_mesh(
            out_dir / f"tifxyz_R{rank_i}_{lbl}",
            surf_world_l2,
            voxel_size_um=sp_l2,
            scale=0.05,
            uuid=f"PHerc1203_2p4um_L2_R{rank_i}_{lbl}",
            extra_meta={"scroll": "PHerc1203", "volume_id": "20260319130212", "level": 2, "tri_score": round(tri_score, 2)},
        )

        # Render 6-panel Forensic Proof with 5 mm scale bar!
        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / sp_l2))
        axes[0, 0].plot([36, 36 + sb_px], [u_len - 36, u_len - 36], color="#22c55e", lw=4)
        axes[0, 0].text(36 + sb_px / 2, u_len - 54, "5 mm (9.61 um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{lbl} | flat={qa['flat_frac']*100:.0f}% lock={qa['locked_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")

        axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-3D-v6.1 (dn={best_dn:+.1f}) | p995={p3d_p995:.3f} med={p3d_med:.3f} pol={p3d_pol:+.2f}", fontsize=9, fontweight="bold")

        axes[0, 2].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, r4_p995))
        axes[0, 2].set_title(f"2) Reader-V4 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.3f}", fontsize=9, fontweight="bold")

        axes[1, 0].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, a3_p995))
        axes[1, 0].set_title(f"3) Argus-V3 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.3f}", fontsize=9, fontweight="bold")

        axes[1, 1].imshow(tri_map, cmap="inferno", vmin=0.0, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus (v6.1 x R4 x A3)^(1/3) | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f}", fontsize=9, fontweight="bold")

        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(tri_map < max(0.28, 0.55 * tri_p995), tri_map)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.72, vmin=0.15, vmax=max(0.55, tri_p995))
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={r_ra:+.2f}", fontsize=9, fontweight="bold")

        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"STRIKE 1: PHerc1203 2.403 um / 77 keV (surface-m7 Sub-Voxel Lock) — R{rank_i} {lbl}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V10_P1203_2P4UM_{int(round(tri_score)):03d}_R{rank_i}_{lbl}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        np.savez_compressed(
            out_dir / f"MESH_R{rank_i}_{lbl}.npz",
            surf_world_l2=surf_world_l2,
            surf_nrm=surf_nrm,
            sv17=sv17,
            p3d=p3d,
            r4=r4_best,
            a3=a3_best,
        )

        # Bonus: native 2.403 um (level-0!) 1.23 x 1.23 mm microscopy render centered on peak tri_map ink!
        try:
            from scipy.ndimage import map_coordinates as _mc  # type: ignore

            pk_u, pk_v = np.unravel_index(int(np.argmax(tri_map)), tri_map.shape)
            u0_z = max(0, min(int(pk_u) - 64, u_len - 128))
            v0_z = max(0, min(int(pk_v) - 64, v_len - 128))
            patch_l2 = surf_world_l2[u0_z : u0_z + 128, v0_z : v0_z + 128]
            # Upsample 4x to 512x512 native 2.403 um coordinates
            z_hr = cv2.resize(patch_l2[:, :, 0] * 4.0, (512, 512), interpolation=cv2.INTER_CUBIC)
            y_hr = cv2.resize(patch_l2[:, :, 1] * 4.0, (512, 512), interpolation=cv2.INTER_CUBIC)
            x_hr = cv2.resize(patch_l2[:, :, 2] * 4.0, (512, 512), interpolation=cv2.INTER_CUBIC)
            Z0_hr, Y0_hr, X0_hr = (int(v) for v in arr_ct_l0.shape)
            za, zb = max(0, int(np.floor(z_hr.min())) - 4), min(Z0_hr, int(np.ceil(z_hr.max())) + 5)
            ya, yb = max(0, int(np.floor(y_hr.min())) - 4), min(Y0_hr, int(np.ceil(y_hr.max())) + 5)
            xa, xb = max(0, int(np.floor(x_hr.min())) - 4), min(X0_hr, int(np.ceil(x_hr.max())) + 5)
            if (zb - za) * (yb - ya) * (xb - xa) <= 180_000_000:
                sub_l0 = np.asarray(arr_ct_l0[za:zb, ya:yb, xa:xb], dtype=np.uint8)
                hr_img = _mc(sub_l0, np.stack([z_hr - za, y_hr - ya, x_hr - xa], axis=0), order=1, mode="nearest", output=np.uint8)
                tri_hr = cv2.resize(tri_map[u0_z : u0_z + 128, v0_z : v0_z + 128], (512, 512), interpolation=cv2.INTER_LINEAR)
                fig_z, ax_z = plt.subplots(1, 2, figsize=(12, 6), dpi=140)
                lo_h, hi_h = np.percentile(hr_img, [2, 98])
                ax_z[0].imshow(hr_img, cmap="gray", vmin=lo_h, vmax=hi_h)
                ax_z[0].set_title(f"Native 2.403 um CT Peak Zoom (1.23x1.23 mm) — R{rank_i}", fontsize=10, fontweight="bold")
                ax_z[1].imshow(hr_img, cmap="gray", vmin=lo_h, vmax=hi_h)
                ax_z[1].imshow(np.ma.masked_where(tri_hr < 0.25, tri_hr), cmap="inferno", alpha=0.55, vmin=0.20, vmax=max(0.55, tri_p995))
                ax_z[1].set_title("Native 2.403 um CT + 3-Way Consensus Overlay", fontsize=10, fontweight="bold")
                for a in ax_z:
                    a.axis("off")
                fig_z.savefig(out_dir / f"ZOOM_2P4UM_R{rank_i}_{lbl}.png", bbox_inches="tight")
                plt.close(fig_z)
        except Exception as exc_hr:
            print(f"    (2.4um L0 zoom skipped: {exc_hr})")

        srec = {
            "rank": rank_i,
            "label": lbl,
            "peak_world_l2": prec["peak_world_l2"],
            "qa": qa,
            "v61_dn": best_dn,
            "v61_p995": round(p3d_p995, 4),
            "v61_med": round(p3d_med, 4),
            "v61_pol": round(p3d_pol, 4),
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "r_3d_r4": round(r_34, 4),
            "r_r4_a3": round(r_ra, 4),
            "tri_p995": round(tri_p995, 4),
            "tri_score": round(tri_score, 2),
            "png": png_p.name,
            "tifxyz_dir": mesh_dir.name,
            "elapsed_s": round(time.time() - ts, 1),
        }
        sheet_results.append(srec)
        print(f"  [SHEET #{rank_i} {lbl:22s}] TriScore={tri_score:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | v6.1={p3d_p995:.3f}(pol={p3d_pol:+.2f}) R4={r4_p995:.3f}(pol={r4_pol:+.2f}) A3={a3_p995:.3f}(pol={a3_pol:+.2f}) | r(3D,R4)={r_34:+.2f} r(R4,A3)={r_ra:+.2f} | {srec['elapsed_s']:.1f}s")

        del ct_slab, surf_slab, sv17
        gc.collect()

    out_json = {"stage1_probes": probe_recs, "stage2_sheets": sheet_results, "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / "V10_PHERC1203_2P4UM_RANKED.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n=== STRIKE 1 PHerc1203 2.403um COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===")


if __name__ == "__main__":
    main()
