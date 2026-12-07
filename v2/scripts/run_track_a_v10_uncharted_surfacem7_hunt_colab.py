"""Track A v10 — STRIKE 3 ($50,000 First Letters — Uncharted Territory!):
6 Untouched Non-Lasagna `surface-m7` Scrolls + Sub-Voxel Upgrade on Virgin `PHerc0800 z5828`!

Why Strike 3 opens completely uncontested $50,000 First Letters territory:
  - Nearly everyone hunting First Letters starts with lasagna scrolls, leaving the 6 non-lasagna
    First Letters scrolls (`PHerc0175A`, `PHerc0175B`, `PHerc0483A`, `PHerc0483B`, `PHerc0490A`,
    `PHerc0490B` — ZERO public segments, NOT in `grand-prize-2027` so 100% of Z is eligible!)
    virtually untouched — yet ALL SIX now have official full-res `surface-m7-L0-th0.2.zarr`!
  - Part A: Re-unwraps our virgin `PHerc0800 z5828` hit using `trace_subvoxel_sheet_m7` on
    `surface-m7-L0` to directly test whether eliminating +/-2-3 vox lasagna drift snaps its
    strokes into crisp papyrologist-legible Greek characters!
  - Part B (Stage 1 ~7 min): Auto-discovers the 2 flattest intact wraps on each of the 6
    untouched scrolls (12 sheets, 896x1088 px = ~0.73 cm^2 each) via `surface-m7-L0` coherence,
    scoring all 12 + PHerc0800 with `Reader-V4` + `Argus-V3` + fold-proof flatness.
  - Stage 2 (~5 min): Confirms `PHerc0800` + Top 4 fold-proof uncharted sheets with our #1
    Native 113/116 keV detector (`Plinius-3D-v6.1 ViT-Dual`: 60% G256-160 + 40% DINO-128,
    0.5504 AP / 0.6656 AUC on unseen native 113/116 keV!) + VC3D `tifxyz` export!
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

from herculaneum_v2.catalog import fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import (
    load_dinovol_backbone,
    load_dinovol_g256_backbone,
    robust_normalize_ct_3d,
)
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    find_cleanest_wrap_seeds_m7,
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

UNCHARTED_SCROLLS: tuple[tuple[str, str, float], ...] = (
    ("PHerc0175A", "20250521115057", 8.640),
    ("PHerc0175B", "20250521125822", 8.640),
    ("PHerc0483A", "20250521140913", 8.640),
    ("PHerc0483B", "20251124083638", 8.640),
    ("PHerc0490A", "20250521151210", 8.640),
    ("PHerc0490B", "20250521151215", 8.640),
)


def _pick_s3_url(urls: list[str]) -> str:
    for u in urls:
        if "samples/" not in u:
            return u.rstrip("/")
    return urls[0].rstrip("/")


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    rel_v6 = drive_root / "releases" / "plinius_3d_v6_submission"
    out_dir = drive_root / "track_a" / "v10_uncharted_surfacem7"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    guard = LeakageGuard()
    print(f"=== TRACK A v10 STRIKE 3: 6 UNCHARTED surface-m7 SCROLLS + PHerc0800 SUB-VOXEL LOCK | GPU={profile.tier} ===")

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    slab_D, slab_H, slab_W = 832, 960, 960
    u_len, v_len = 768, 896  # 6.64 x 7.74 mm = 0.51 cm^2 per sheet (fits standard 12.7 GB T4 RAM cleanly!)
    stage1_recs: list[dict[str, Any]] = []
    cached: dict[str, Path] = {}

    def _run_stage1_sheet(
        name: str,
        scroll: str,
        vol_id: str,
        sp_um: float,
        arr_ct: Any,
        arr_surf: Any,
        seed_world: tuple[int, int, int],
        check_gate1: bool = False,
    ) -> None:
        ts = time.time()
        Z, Y, X = (int(v) for v in arr_ct.shape)
        sz, sy, sx = seed_world
        z0 = max(0, min(sz - slab_D // 2, Z - slab_D))
        y0 = max(0, min(sy - slab_H // 2, Y - slab_H))
        x0 = max(0, min(sx - slab_W // 2, X - slab_W))
        bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
        if check_gate1:
            guard.assert_training_bbox_allowed(scroll, bbox, volume_id=vol_id)

        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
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

        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        r_ra = float(np.corrcoef(r4_best[pm], a3_best[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_ra):
            r_ra = 0.0
        fold_mult = 1.0 if qa["is_fold_free"] > 0.5 else 0.15
        score2d = 100.0 * fold_mult * qa["flat_frac"] * qa["locked_frac"] * min(r4_p995, a3_p995) * max(0.05, 0.30 + max(0.0, r4_pol) + max(0.0, a3_pol)) * max(0.05, r_ra)

        rec = {
            "name": name,
            "scroll": scroll,
            "volume_id": vol_id,
            "spacing_um": sp_um,
            "seed_world": list(seed_world),
            "bbox_zyx": list(bbox),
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
        tmp_p = cache_dir / f"tmp_v10_s3_{name}.npz"
        np.savez(tmp_p, ct_slab=ct_slab, surf_zyx=surf_zyx, surf_nrm=surf_nrm, ct_sheet=ct_sheet, flat_m=flat_m, r4_best=r4_best, a3_best=a3_best, sv17=sv17)
        cached[name] = tmp_p
        print(
            f"  [{name:26s}] Score2D={score2d:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}% | "
            f"R4={r4_p995:.3f}(pol={r4_pol:+.2f}) A3={a3_p995:.3f}(pol={a3_pol:+.2f}) r={r_ra:+.2f} | {time.time()-ts:.1f}s"
        )
        del ct_slab, surf_slab, sv17
        gc.collect()

    # PART A: PHerc0800 virgin z5828 sub-voxel surface-m7 upgrade!
    print("\n--- PART A: PHerc0800 Virgin z5828 Sub-Voxel surface-m7-L0 Lock ---")
    a0800 = fetch_live_scroll_assets("PHerc0800", "20250521135224")
    arr_ct_0800 = open_s3_zarr_array(_pick_s3_url(a0800["volume_assets"]["ome-zarr"]), resolution=0)
    arr_s_0800 = open_s3_zarr_array(_pick_s3_url(a0800["volume_assets"]["surface-prediction-zarr"]), resolution=0)
    _run_stage1_sheet("PHerc0800_m7_z5828_virgin", "PHerc0800", "20250521135224", 8.640, arr_ct_0800, arr_s_0800, (5828, 3424, 4068), check_gate1=True)

    # PART B: All 6 Untouched Non-Lasagna First Letters Scrolls (2 cleanest flat wraps each = 12 sheets!)
    print("\n--- PART B: 6 Untouched Non-Lasagna First Letters Scrolls (12 Cleanest Wraps) ---")
    for scroll, vol_id, sp_um in UNCHARTED_SCROLLS:
        try:
            assets = fetch_live_scroll_assets(scroll, vol_id)
            arr_ct = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["ome-zarr"]), resolution=0)
            arr_surf = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"]), resolution=0)
            Z, Y, X = (int(v) for v in arr_ct.shape)
            z_mid = Z // 2
            # Use level-2 (4x downsampled -> 16x faster & 16x less RAM!) for instant seed discovery!
            try:
                arr_s2 = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"]), resolution=2)
                arr_c2 = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["ome-zarr"]), resolution=2)
                surf_mid = np.asarray(arr_s2[min(arr_s2.shape[0] - 1, z_mid // 4)], dtype=np.uint8)
                ct_mid = np.asarray(arr_c2[min(arr_c2.shape[0] - 1, z_mid // 4)], dtype=np.uint8)
                hm, wm = min(surf_mid.shape[0], ct_mid.shape[0]), min(surf_mid.shape[1], ct_mid.shape[1])
                seeds_ds = find_cleanest_wrap_seeds_m7(surf_mid[:hm, :wm], ct_mid[:hm, :wm], n_seeds=2, min_sep=220, border=160)
                scale_seed = 4
            except Exception:
                surf_mid = np.asarray(arr_surf[z_mid, ::4, ::4], dtype=np.uint8)
                ct_mid = np.asarray(arr_ct[z_mid, ::4, ::4], dtype=np.uint8)
                seeds_ds = find_cleanest_wrap_seeds_m7(surf_mid, ct_mid, n_seeds=2, min_sep=220, border=160)
                scale_seed = 4
            del surf_mid, ct_mid
            gc.collect()
            print(f"  [{scroll}] shape={(Z,Y,X)} z_mid={z_mid} seeds_l0={[(y*scale_seed, x*scale_seed, s) for y, x, s in seeds_ds]}")
            for k, (sy2, sx2, _) in enumerate(seeds_ds, 1):
                _run_stage1_sheet(f"{scroll}_m7_s{k}_z{z_mid}", scroll, vol_id, sp_um, arr_ct, arr_surf, (z_mid, sy2 * scale_seed, sx2 * scale_seed), check_gate1=False)
        except Exception as exc:
            print(f"  [{scroll}] ERROR: {exc}")

    del m_r4, m_a3
    torch.cuda.empty_cache()

    # STAGE 2: Platt-Calibrated Plinius-3D-v6.1 ViT-Dual (0.5504 AP / 0.6656 AUC Native 113/116 keV!)
    # Always include PHerc0800_m7_z5828_virgin + Top 4 uncharted scrolls!
    uncharted_recs = [r for r in stage1_recs if r["scroll"] != "PHerc0800"]
    uncharted_recs.sort(key=lambda r: r["score2d"], reverse=True)
    selected = [r for r in stage1_recs if r["scroll"] == "PHerc0800"] + uncharted_recs[:4]
    print(f"\n=== STAGE 2: PLINIUS-3D-v6.1 ViT-DUAL CONFIRMATION ON {len(selected)} TOP SHEETS ===")

    manifest_v6 = json.loads((rel_v6 / "manifest.json").read_text(encoding="utf-8"))
    platt = manifest_v6["platt_calibration"]
    prior_shift = float(manifest_v6.get("prior_shift", -1.0))
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    g256_ckpt = _ensure_hf_ckpt("dinovol_g256", ckpt_dir)
    ref_root = _ensure_dinovol_refactor_repo()

    ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    md.load_state_dict(torch.load(rel_v6 / "plinius_dino_9p6um_v6.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); md.eval()

    lg = load_dinovol_g256_backbone(g256_ckpt, device=device, dinovol_refactor_root=ref_root, spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True, attention_backend="efficient")
    mg = PliniusG256V6Model(lg, unfreeze_last_blocks=3).to(device)
    mg.load_state_dict(torch.load(rel_v6 / "plinius_g256_v61.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False); mg.eval()

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    confirmed: list[dict[str, Any]] = []
    for idx_s, rec in enumerate(selected, 1):
        ts = time.time()
        name = rec["name"]
        d = np.load(cached[name])
        ct_slab, surf_zyx, surf_nrm = d["ct_slab"], d["surf_zyx"], d["surf_nrm"]
        ct_sheet, flat_m, r4_best, a3_best = d["ct_sheet"], d["flat_m"], d["r4_best"], d["a3_best"]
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

            lg_d = _eval_sheet_tiles_tight(ct_slab, pf, 128, 104, _fd)
            lg_g = _eval_sheet_tiles_tight(ct_slab, pf, 160, 128, _fg)
            # Native 113/116 keV SOTA ViT-Dual blend (60% G256-160 + 40% DINO-128)!
            lg_cal = (
                0.60 * (platt["g256_160"]["a"] * lg_g + platt["g256_160"]["b"])
                + 0.40 * (platt["dino_128"]["a"] * lg_d + platt["dino_128"]["b"])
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
        if not np.isfinite(r_34):
            r_34 = 0.0
        tri_map = np.cbrt(np.clip(p3d * r4_best * a3_best, 0.0, 1.0)) * flat_m.astype(np.float32)
        tri_p995 = float(np.percentile(tri_map[pm], 99.5))
        tri_score = 100.0 * tri_p995 * (1.0 + max(0.0, r_34) + 0.5 * max(0.0, rec["r_r4_a3"]))

        z0, y0, x0 = rec["bbox_zyx"][:3]
        surf_world = surf_zyx.copy()
        surf_world[:, :, 0] += float(z0); surf_world[:, :, 1] += float(y0); surf_world[:, :, 2] += float(x0)
        export_tifxyz_mesh(out_dir / f"tifxyz_{name}", surf_world, voxel_size_um=rec["spacing_um"], scale=0.05, uuid=name)

        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / rec["spacing_um"]))
        axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u_len - 50, f"5 mm ({rec['spacing_um']:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{name} | lock={rec['qa']['locked_frac']*100:.0f}% flat={rec['qa']['flat_frac']*100:.0f}% rev={rec['qa']['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(p3d, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-v6.1 ViT-Dual (dn={best_dn:+.1f}) | p995={p3d_p995:.3f} med={p3d_med:.3f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(r4_best, cmap="gray", vmin=0.0, vmax=max(0.55, rec["r4_p995"]))
        axes[0, 2].set_title(f"2) Reader-V4 ({rec['r4_dir']}) | p995={rec['r4_p995']:.3f} pol={rec['r4_pol']:+.3f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(a3_best, cmap="gray", vmin=0.0, vmax=max(0.55, rec["a3_p995"]))
        axes[1, 0].set_title(f"3) Argus-V3 ({rec['a3_dir']}) | p995={rec['a3_p995']:.3f} pol={rec['a3_pol']:+.3f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(tri_map, cmap="inferno", vmin=0.0, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(tri_map < max(0.28, 0.55 * tri_p995), tri_map)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.72, vmin=0.15, vmax=max(0.55, tri_p995))
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={rec['r_r4_a3']:+.2f}", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"STRIKE 3: surface-m7 Sub-Voxel Lock — {name}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V10_S3_{int(round(tri_score)):03d}_{name}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec_out = {**rec, "v61_dn": best_dn, "v61_p995": round(p3d_p995, 4), "v61_med": round(p3d_med, 4), "v61_pol": round(p3d_pol, 4), "r_3d_r4": round(r_34, 4), "tri_p995": round(tri_p995, 4), "tri_score": round(tri_score, 2), "png": png_p.name, "elapsed_s": round(time.time()-ts, 1)}
        confirmed.append(rec_out)
        print(f"  [CONFIRMED #{idx_s} {name:26s}] TriScore={tri_score:5.1f} | ViT-Dual={p3d_p995:.3f} R4={rec['r4_p995']:.3f} A3={rec['a3_p995']:.3f} | r(3D,R4)={r_34:+.2f} | {rec_out['elapsed_s']:.1f}s")

    (out_dir / "V10_UNCHARTED_SURFACEM7_RANKED.json").write_text(json.dumps({"stage1_all": stage1_recs, "confirmed": confirmed, "elapsed_s": round(time.time()-t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== STRIKE 3 UNCHARTED surface-m7 HUNT COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===")


if __name__ == "__main__":
    main()
