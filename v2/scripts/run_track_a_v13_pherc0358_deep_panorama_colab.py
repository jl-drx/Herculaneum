"""Track A v13C (acc3) — PHerc0358_z4423_s2 Deep Panoramic Campaign ($50,000 First Letters!).

Targets our single cleanest 113/116 keV foothold across all 17 official First Letters scrolls:
  - `PHerc0358_z4423_s2` (`seed_world = [4423, 5012, 3392]`, `20250821151737`, `9.362 um / 113 keV`,
    0 public segments, 100% Z eligible!):
      * lock=94%, flat=87%, rev=0.0%
      * R4=0.732 (pol=+0.40, rev), A3=0.907 (pol=+0.56, rev), r(3D,R4)=+0.27
      * Two parallel horizontal bands (~3.5 mm spacing) separated by a clean dark inter-line gap!

Traces 12 wide ~1.0 cm^2 (`960x1024` px = `9.0 x 9.6 mm`) sub-voxel `surface-m7-L0` sheets:
  - 5 continuous vertical column steps along the exact same wrap (`z = 2783, 3603, 4423, 5243, 6063`
    spanning ~3.8 cm continuous column height!)
  - 4 adjacent wraps at `z = 4423` (`-44, -22, +22, +44` vox along surface normal)
  - 3 lateral/broad probes (`z = 4423` stepped left/right + `z = 7372` cleanest wrap)
  - Saves full 12-panel contact sheet `STAGE1_ALL12_PHerc0358.png`, confirms Top 4 with recto
    autofocus + `Plinius-3D-v6.1 Champion` (1.10% FPR), exports VC3D `tifxyz`, AND saves compressed
    `SV17` `.npz` stacks for Top 4 so `Plinius-Surface-116keV` (from v13B) can immediately re-score them!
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
    step_to_distinct_wrap_m7,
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


def _pick_s3_url(urls: list[str]) -> str:
    for u in urls:
        if "samples/" not in u:
            return u.rstrip("/")
    return urls[0].rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v13C: PHerc0358_z4423_s2 Deep Panorama")
    parser.add_argument("--release-dir", type=Path, default=Path("/content/plinius_v6_release"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v13_pherc0358_pano"))
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    scroll, vol_id, sp_um = "PHerc0358", "20250821151737", 9.362
    main_seed = (4423, 5012, 3392)
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_v6 = args.release_dir

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v13C: PHerc0358_z4423_s2 12-SHEET DEEP PANORAMA | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets(scroll, vol_id)
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct = open_s3_zarr_array(ct_url, resolution=0)
    arr_surf = open_s3_zarr_array(surf_url, resolution=0)
    Z, Y, X = (int(v) for v in arr_ct.shape)
    print(f"Opened {scroll} shape={(Z, Y, X)}", flush=True)

    # First trace a compact reference around main_seed to get exact local normal & tangent for stepping!
    sz, sy, sx = main_seed
    ref_D, ref_H, ref_W = 256, 512, 512
    rz0, ry0, rx0 = max(0, sz - ref_D // 2), max(0, sy - ref_H // 2), max(0, sx - ref_W // 2)
    ref_ct = np.asarray(arr_ct[rz0 : rz0 + ref_D, ry0 : ry0 + ref_H, rx0 : rx0 + ref_W], dtype=np.uint8)
    ref_s = np.asarray(arr_surf[rz0 : rz0 + ref_D, ry0 : ry0 + ref_H, rx0 : rx0 + ref_W], dtype=np.uint8)
    r_zyx, r_nrm, _, _ = trace_subvoxel_sheet_m7(ref_s, ref_ct, seed_zyx_local=(sz - rz0, sy - ry0, sx - rx0), u_len=192, v_len=384)
    mid_nrm = r_nrm[96, 192]  # (ny, nx)
    # Lateral endpoints along the exact wrap!
    lat_L = (int(round(r_zyx[96, 24, 0] + rz0)), int(round(r_zyx[96, 24, 1] + ry0)), int(round(r_zyx[96, 24, 2] + rx0)))
    lat_R = (int(round(r_zyx[96, 360, 0] + rz0)), int(round(r_zyx[96, 360, 1] + ry0)), int(round(r_zyx[96, 360, 2] + rx0)))

    # Compute 4 adjacent wraps at z=4423
    wrap_seeds: list[tuple[str, tuple[int, int, int]]] = []
    for tag_w, dn_w in (("wrap_wm44", -44), ("wrap_wm22", -22), ("wrap_wp22", 22), ("wrap_wp44", 44)):
        _, sy_w, sx_w = step_to_distinct_wrap_m7(ref_s, sz - rz0, sy - ry0, sx - rx0, shift_vox=float(dn_w))
        wrap_seeds.append((tag_w, (sz, int(ry0 + sy_w), int(rx0 + sx_w))))
    del ref_ct, ref_s
    gc.collect()

    # Also find cleanest seed at z=7372 (from v12 r(R4,A3)=+0.93)
    try:
        arr_s2 = open_s3_zarr_array(surf_url, resolution=2)
        arr_c2 = open_s3_zarr_array(ct_url, resolution=2)
        s_mid = np.asarray(arr_s2[7372 // 4], dtype=np.uint8)
        c_mid = np.asarray(arr_c2[7372 // 4], dtype=np.uint8)
        hm, wm = min(s_mid.shape[0], c_mid.shape[0]), min(s_mid.shape[1], c_mid.shape[1])
        z7372_seeds = find_cleanest_wrap_seeds_m7(s_mid[:hm, :wm], c_mid[:hm, :wm], n_seeds=2, min_sep=180, border=140)
        z7372_pick = (7372, int(z7372_seeds[-1][0] * 4), int(z7372_seeds[-1][1] * 4))
    except Exception:
        z7372_pick = (7372, sy, sx)

    sheet_plan: list[tuple[str, tuple[int, int, int]]] = [
        ("col_up1640_z2783", (2783, sy, sx)),
        ("col_up820_z3603", (3603, sy, sx)),
        ("col_main_z4423", main_seed),
        ("col_dn820_z5243", (5243, sy, sx)),
        ("col_dn1640_z6063", (6063, sy, sx)),
        *wrap_seeds,
        ("lat_left_z4423", lat_L),
        ("lat_right_z4423", lat_R),
        ("broad_z7372_s2", z7372_pick),
    ]

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    slab_D, slab_H, slab_W = 1024, 1088, 1088
    u_len, v_len = 960, 1024  # 9.0 x 9.6 mm = 0.86 cm^2 per sheet!
    stage1_recs: list[dict[str, Any]] = []
    cached: dict[str, Path] = {}
    thumbs: list[tuple[str, np.ndarray, str]] = []

    for idx_p, (tag, seed_w) in enumerate(sheet_plan, 1):
        ts = time.time()
        pz, py, px = seed_w
        z0 = max(0, min(pz - slab_D // 2, Z - slab_D))
        y0 = max(0, min(py - slab_H // 2, Y - slab_H))
        x0 = max(0, min(px - slab_W // 2, X - slab_W))
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        lz = int(np.clip(pz - z0, 48, slab_D - 49))
        ly = int(np.clip(py - y0, 48, slab_H - 49))
        lx = int(np.clip(px - x0, 48, slab_W - 49))
        # Snap to nearest ridge within +/-20 px for vertical/lateral steps
        win = surf_slab[lz, max(0, ly - 20) : ly + 21, max(0, lx - 20) : lx + 21]
        if win.size > 0 and int(win.max()) >= 50:
            dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - 20) + int(dy_s)
            lx = max(0, lx - 20) + int(dx_s)

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len)
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_best, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_fwd, r4_rev, flat_m, ct_sheet)
        a3_best, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_fwd, a3_rev, flat_m, ct_sheet)

        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        r_ra = float(np.corrcoef(r4_best[pm], a3_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_ra): r_ra = 0.0
        r4_med = float(np.median(r4_best[pm]))
        a3_med = float(np.median(a3_best[pm]))
        fold_mult = 1.0 if qa["is_fold_free"] > 0.5 else 0.15
        score2d = 100.0 * fold_mult * qa["flat_frac"] * qa["locked_frac"] * min(max(0.0, r4_p995 - r4_med), max(0.0, a3_p995 - a3_med)) * max(0.05, 0.25 + max(0.0, r4_pol) + max(0.0, a3_pol)) * max(0.05, r_ra)

        rec = {
            "name": tag,
            "seed_world": [z0 + lz, y0 + ly, x0 + lx],
            "bbox_zyx": [z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W],
            "qa": qa,
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "r4_dir": r4_dir,
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "a3_dir": a3_dir,
            "r_r4_a3": round(r_ra, 4),
            "score2d": round(float(score2d), 2),
        }
        stage1_recs.append(rec)
        tmp_p = cache_dir / f"tmp_v13_0358_{tag}.npz"
        np.savez(tmp_p, ct_slab=ct_slab, surf_zyx=surf_zyx, surf_nrm=surf_nrm, ct_sheet=ct_sheet, flat_m=flat_m, r4_best=r4_best, a3_best=a3_best, sv17=sv17)
        cached[tag] = tmp_p
        th = cv2.resize(r4_best, (320, 300), interpolation=cv2.INTER_AREA)
        thumbs.append((tag, th, f"S={score2d:.1f} R4={r4_p995:.2f}({r4_pol:+.2f},{r4_dir}) A3={a3_p995:.2f}({a3_pol:+.2f})"))
        print(
            f"  [{idx_p:2d}/12 {tag:18s}] S2D={score2d:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% "
            f"rev={qa['reversal_frac']*100:.1f}% | R4={r4_p995:.3f}({r4_pol:+.2f},{r4_dir}) A3={a3_p995:.3f}({a3_pol:+.2f}) r={r_ra:+.2f} | {time.time()-ts:.1f}s",
            flush=True,
        )
        del ct_slab, surf_slab, sv17
        gc.collect()

    # Save full 3x4 Stage-1 Contact Sheet!
    fig, axes = plt.subplots(3, 4, figsize=(20, 14), dpi=130)
    for i, ax in enumerate(axes.ravel()):
        if i < len(thumbs):
            nm, th, sub = thumbs[i]
            ax.imshow(th, cmap="gray", vmin=0.0, vmax=max(0.55, float(np.percentile(th, 99.5))))
            ax.set_title(f"#{i+1} {nm}\n{sub}", fontsize=8, fontweight="bold")
        ax.axis("off")
    plt.suptitle("TRACK A v13C: PHerc0358_z4423_s2 — ALL 12 WIDE (~0.86 cm^2) SUB-VOXEL surface-m7 SHEETS", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "STAGE1_ALL12_PHerc0358.png", bbox_inches="tight")
    plt.close(fig)

    # Select Top-4 (always include col_main_z4423 + Top 3 others!)
    others = sorted([r for r in stage1_recs if r["name"] != "col_main_z4423"], key=lambda r: r["score2d"], reverse=True)
    selected = [r for r in stage1_recs if r["name"] == "col_main_z4423"] + others[: args.top_k - 1]
    keep = {r["name"] for r in selected}
    for nm, tp in list(cached.items()):
        if nm not in keep and tp.exists():
            tp.unlink()

    del m_r4, m_a3
    torch.cuda.empty_cache()

    # STAGE 2: Plinius-3D-v6.1 Champion (1.10% FPR) on Top 4!
    print(f"\n=== STAGE 2: PLINIUS-3D-v6.1 CHAMPION ON TOP {len(selected)} PHerc0358 SHEETS ===", flush=True)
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
    sp_t = torch.tensor([sp_um], dtype=torch.float32, device=device)

    confirmed: list[dict[str, Any]] = []
    for idx_s, rec in enumerate(selected, 1):
        ts = time.time()
        name = rec["name"]
        d = np.load(cached[name])
        ct_slab, surf_zyx, surf_nrm = d["ct_slab"], d["surf_zyx"], d["surf_nrm"]
        ct_sheet, flat_m, r4_best, a3_best, sv17 = d["ct_sheet"], d["flat_m"], d["r4_best"], d["a3_best"], d["sv17"]
        # Save compact SV17 so Plinius-Surface-116keV (v13B) can immediately re-score it!
        np.savez_compressed(out_dir / f"SV17_PHerc0358_{name}.npz", sv17=sv17, ct_sheet=ct_sheet, flat_m=flat_m)
        D, H, W = ct_slab.shape
        sub_zyx, sub_nrm = surf_zyx[::2, ::2], surf_nrm[::2, ::2]

        face_probs: dict[float, np.ndarray] = {}
        for dn in (-2.0, 0.0, 2.0):
            pf = sub_zyx.copy()
            pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * sub_nrm[:, :, 0], 2.0, H - 3.0)
            pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * sub_nrm[:, :, 1], 2.0, W - 3.0)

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
        p3d_med = float(np.median(p3d[pm]))
        r_34 = float(np.corrcoef(p3d[pm], r4_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_34): r_34 = 0.0
        tri_map = np.cbrt(np.clip(p3d * r4_best * a3_best, 0.0, 1.0)) * flat_m.astype(np.float32)
        tri_p995 = float(np.percentile(tri_map[pm], 99.5))
        tri_score = 100.0 * tri_p995 * (0.5 + 2.0 * max(0.0, r_34) + 0.5 * max(0.0, rec["r_r4_a3"]))

        z0, y0, x0 = rec["bbox_zyx"][:3]
        surf_world = surf_zyx.copy()
        surf_world[:, :, 0] += float(z0); surf_world[:, :, 1] += float(y0); surf_world[:, :, 2] += float(x0)
        export_tifxyz_mesh(out_dir / f"tifxyz_PHerc0358_{name}", surf_world, voxel_size_um=sp_um, scale=0.05, uuid=f"PHerc0358_{name}")

        fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / sp_um))
        axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u_len - 50, f"5 mm ({sp_um:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"PHerc0358_{name} | lock={rec['qa']['locked_frac']*100:.0f}% flat={rec['qa']['flat_frac']*100:.0f}% rev={rec['qa']['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-v6.1 Champ (dn={best_dn:+.1f}) | p995={p3d_p995:.3f} med={p3d_med:.3f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, rec["r4_p995"]))
        axes[0, 2].set_title(f"2) Reader-V4 ({rec['r4_dir']}) | p995={rec['r4_p995']:.3f} pol={rec['r4_pol']:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, rec["a3_p995"]))
        axes[1, 0].set_title(f"3) Argus-V3 ({rec['a3_dir']}) | p995={rec['a3_p995']:.3f} pol={rec['a3_pol']:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(tri_map, cmap="inferno", vmin=0.0, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(tri_map < max(0.25, 0.52 * tri_p995), tri_map)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, tri_p995))
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={rec['r_r4_a3']:+.2f}", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v13C PHerc0358 Deep Panorama — {name} (r(3D,R4)={r_34:+.2f})", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V13C_PHerc0358_{int(round(tri_score)):03d}_R{idx_s}_{name}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec_out = {**rec, "v61_dn": best_dn, "v61_p995": round(p3d_p995, 4), "v61_med": round(p3d_med, 4), "r_3d_r4": round(r_34, 4), "tri_p995": round(tri_p995, 4), "tri_score": round(tri_score, 2), "png": png_p.name, "elapsed_s": round(time.time() - ts, 1)}
        confirmed.append(rec_out)
        print(f"  [CONFIRMED #{idx_s} {name:18s}] TriScore={tri_score:5.1f} | Champ={p3d_p995:.3f}(m={p3d_med:.2f}) R4={rec['r4_p995']:.3f} A3={rec['a3_p995']:.3f} | r(3D,R4)={r_34:+.2f} | {rec_out['elapsed_s']:.1f}s", flush=True)

    confirmed.sort(key=lambda r: r["tri_score"], reverse=True)
    (out_dir / "V13C_PHERC0358_RANKED.json").write_text(
        json.dumps({"stage1_all": stage1_recs, "confirmed": confirmed, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v13C PHerc0358 DEEP PANORAMA COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
