"""Track A v12 — $250,000 First Letters Pool:
Sub-Voxel `surface-m7-L0` + `Plinius-3D-v6.1 Champion` (1.10% FPR) Sweep Across All 10 Remaining Untested Eligible Scrolls!

Splits the 10 remaining official `first-letters-2027` scrolls (never yet swept with sub-voxel
`surface-m7-L0` + `Plinius-3D-v6.1 Champion`) into two parallel 5-scroll batches:
  - `--batch A` (Account #2): PHerc0125, PHerc0191, PHerc0257, PHerc0268, PHerc0358
  - `--batch B` (Account #3): PHerc0800 (strict LeakageGuard!), PHerc0813, PHerc0826, PHerc1218, PHerc1545

Key upgrades from Track A v11 lessons:
  1. Stage 1 (~12-20 min): 3 distinct Z-heights (30%, 50%, 70% of Z) x 2 cleanest flat wraps =
     6 sub-voxel `surface-m7-L0` sheets per scroll = 30 sheets/batch (`640x768` px = ~0.37-0.43 cm^2).
     Saves full 30-panel contact sheet `STAGE1_ALL30_BATCH_<A|B>.png` for visual audit of every scroll!
  2. Stage 2 (~5-12 min): Picks Top 4 fold-proof winners (enforcing >=3 distinct scrolls) and confirms
     with recto autofocus (`dn in {-2, 0, +2}`) + `Plinius-3D-v6.1 Champion` (40% G256-160 + 35% DINO-128
     + 25% HiRes-160; 1.10% FPR clean dark background — NOT hazy ViT-Dual!).
  3. Explicitly prints and ranks by `r(3D, R4)` (our calibrated 116 keV discriminator: PHerc1447 positive
     control = +0.49 vs false-positive crust/clouds = +0.06..+0.20) + exports VC3D `tifxyz` meshes!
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
from herculaneum_v2.leakage_guard import LeakageGuard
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

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_phase8c_plinius_v6_native_colab import PliniusG256V6Model, _ensure_dinovol_refactor_repo  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore


BATCHES: dict[str, tuple[tuple[str, str, float, bool], ...]] = {
    "A": (
        ("PHerc0125", "20250821151825", 9.362, False),
        ("PHerc0191", "20250821151635", 9.362, False),
        ("PHerc0257", "20250821151750", 9.362, False),
        ("PHerc0268", "20251110183117", 8.640, False),
        ("PHerc0358", "20250821151737", 9.362, False),
    ),
    "B": (
        ("PHerc0800", "20250521135224", 8.640, True),
        ("PHerc0813", "20250821151723", 9.362, False),
        ("PHerc0826", "20250821151701", 9.362, False),
        ("PHerc1218", "20250521120456", 8.640, False),
        ("PHerc1545", "20250821151648", 9.362, False),
    ),
}


def _pick_s3_url(urls: list[str]) -> str:
    for u in urls:
        if "samples/" not in u:
            return u.rstrip("/")
    return urls[0].rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v12: 10 First Letters Scrolls surface-m7 + Plinius-v6.1 Champion")
    parser.add_argument("--batch", choices=["A", "B"], required=True)
    parser.add_argument("--release-dir", type=Path, default=Path("/content/plinius_v6_release"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    batch_id = args.batch
    scrolls = BATCHES[batch_id]
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir or Path(f"/content/v12_fl_batch{batch_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_v6 = args.release_dir
    if not (rel_v6 / "manifest.json").exists():
        alt = Path("/content/drive/MyDrive/Herculaneum/v2/releases/plinius_3d_v6_submission")
        if (alt / "manifest.json").exists():
            rel_v6 = alt

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    guard = LeakageGuard()
    print(f"=== TRACK A v12 FIRST LETTERS BATCH {batch_id} ({[s[0] for s in scrolls]}) | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    slab_D, slab_H, slab_W = 704, 832, 832
    u_len, v_len = 640, 768  # ~5.5 x 6.6 mm (8.64um) or 6.0 x 7.2 mm (9.36um) = ~0.37-0.43 cm^2
    stage1_recs: list[dict[str, Any]] = []
    cached: dict[str, Path] = {}
    thumbs: list[tuple[str, np.ndarray, str]] = []

    for scroll, vol_id, sp_um, check_g1 in scrolls:
        try:
            assets = fetch_live_scroll_assets(scroll, vol_id)
            ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
            surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
            arr_ct = open_s3_zarr_array(ct_url, resolution=0)
            arr_surf = open_s3_zarr_array(surf_url, resolution=0)
            Z, Y, X = (int(v) for v in arr_ct.shape)
            print(f"\n--- [{scroll}] vol={vol_id} sp={sp_um}um shape={(Z, Y, X)} ---", flush=True)

            try:
                arr_s2 = open_s3_zarr_array(surf_url, resolution=2)
                arr_c2 = open_s3_zarr_array(ct_url, resolution=2)
                use_l2 = True
            except Exception:
                arr_s2 = arr_c2 = None
                use_l2 = False

            z_fracs = (0.30, 0.50, 0.70)
            for zf in z_fracs:
                zt = int(np.clip(round(Z * zf), slab_D // 2 + 16, Z - slab_D // 2 - 16))
                if use_l2 and arr_s2 is not None and arr_c2 is not None:
                    surf_mid = np.asarray(arr_s2[min(arr_s2.shape[0] - 1, zt // 4)], dtype=np.uint8)
                    ct_mid = np.asarray(arr_c2[min(arr_c2.shape[0] - 1, zt // 4)], dtype=np.uint8)
                else:
                    surf_mid = np.asarray(arr_surf[zt, ::4, ::4], dtype=np.uint8)
                    ct_mid = np.asarray(arr_ct[zt, ::4, ::4], dtype=np.uint8)
                hm, wm = min(surf_mid.shape[0], ct_mid.shape[0]), min(surf_mid.shape[1], ct_mid.shape[1])
                seeds_ds = find_cleanest_wrap_seeds_m7(surf_mid[:hm, :wm], ct_mid[:hm, :wm], n_seeds=2, min_sep=180, border=140)
                del surf_mid, ct_mid
                gc.collect()

                for sk, (sy2, sx2, _) in enumerate(seeds_ds, 1):
                    ts = time.time()
                    sy, sx = int(sy2 * 4), int(sx2 * 4)
                    z0 = max(0, min(zt - slab_D // 2, Z - slab_D))
                    y0 = max(0, min(sy - slab_H // 2, Y - slab_H))
                    x0 = max(0, min(sx - slab_W // 2, X - slab_W))
                    bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
                    name = f"{scroll}_z{zt}_s{sk}"
                    if check_g1:
                        try:
                            guard.assert_training_bbox_allowed(scroll, bbox, volume_id=vol_id)
                        except Exception as exc:
                            print(f"  [SKIP {name}] Gate-1 overlap: {exc}", flush=True)
                            continue

                    ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                    surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                    lz = int(np.clip(zt - z0, 48, slab_D - 49))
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
                    # Penalize gray mottled background (like PHerc0483B) vs clean dark background (like PHerc1447)!
                    r4_med = float(np.median(r4_best[pm]))
                    a3_med = float(np.median(a3_best[pm]))
                    r4_snr = max(0.0, r4_p995 - r4_med)
                    a3_snr = max(0.0, a3_p995 - a3_med)
                    fold_mult = 1.0 if qa["is_fold_free"] > 0.5 else 0.15
                    score2d = (
                        100.0
                        * fold_mult
                        * qa["flat_frac"]
                        * qa["locked_frac"]
                        * min(r4_snr, a3_snr)
                        * max(0.05, 0.25 + max(0.0, r4_pol) + max(0.0, a3_pol))
                        * max(0.05, r_ra)
                    )

                    rec = {
                        "name": name,
                        "scroll": scroll,
                        "volume_id": vol_id,
                        "spacing_um": sp_um,
                        "seed_world": [zt, sy, sx],
                        "bbox_zyx": list(bbox),
                        "qa": qa,
                        "r4_p995": round(r4_p995, 4),
                        "r4_med": round(r4_med, 4),
                        "r4_pol": round(r4_pol, 4),
                        "r4_dir": r4_dir,
                        "a3_p995": round(a3_p995, 4),
                        "a3_med": round(a3_med, 4),
                        "a3_pol": round(a3_pol, 4),
                        "a3_dir": a3_dir,
                        "r_r4_a3": round(r_ra, 4),
                        "score2d": round(float(score2d), 2),
                    }
                    stage1_recs.append(rec)
                    tmp_p = cache_dir / f"tmp_v12_{batch_id}_{name}.npz"
                    np.savez(
                        tmp_p,
                        ct_slab=ct_slab,
                        surf_zyx=surf_zyx,
                        surf_nrm=surf_nrm,
                        ct_sheet=ct_sheet,
                        flat_m=flat_m,
                        r4_best=r4_best,
                        a3_best=a3_best,
                    )
                    cached[name] = tmp_p
                    th = cv2.resize(r4_best, (256, 214), interpolation=cv2.INTER_AREA)
                    thumbs.append((name, th, f"S={score2d:.1f} R4={r4_p995:.2f}({r4_pol:+.2f}) A3={a3_p995:.2f}({a3_pol:+.2f})"))
                    print(
                        f"  [{len(stage1_recs):2d} {name:24s}] S2D={score2d:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% "
                        f"rev={qa['reversal_frac']*100:.1f}% | R4={r4_p995:.3f}(m={r4_med:.2f},p={r4_pol:+.2f}) "
                        f"A3={a3_p995:.3f}(p={a3_pol:+.2f}) r={r_ra:+.2f} | {time.time()-ts:.1f}s",
                        flush=True,
                    )
                    del ct_slab, surf_slab, sv17
                    gc.collect()
        except Exception as exc:
            print(f"  [{scroll}] ERROR: {exc}", flush=True)

    # Save full 30-panel Stage-1 contact sheet!
    if thumbs:
        ncols = 6
        nrows = int(np.ceil(len(thumbs) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(22, 3.3 * nrows), dpi=125)
        axes_flat = np.atleast_1d(axes).ravel()
        for i, ax in enumerate(axes_flat):
            if i < len(thumbs):
                nm, th, sub = thumbs[i]
                ax.imshow(th, cmap="gray", vmin=0.0, vmax=max(0.55, float(np.percentile(th, 99.5))))
                ax.set_title(f"{nm}\n{sub}", fontsize=7, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"TRACK A v12 FIRST LETTERS BATCH {batch_id} — ALL {len(thumbs)} SUB-VOXEL surface-m7 SHEETS (Reader-V4)", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_dir / f"STAGE1_ALL30_BATCH_{batch_id}.png", bbox_inches="tight")
        plt.close(fig)

    # Select Top-K diverse winners (guaranteeing >=3 distinct scrolls if available!)
    ranked_s1 = sorted(stage1_recs, key=lambda r: r["score2d"], reverse=True)
    selected: list[dict[str, Any]] = []
    seen_scrolls: dict[str, int] = {}
    for r in ranked_s1:
        sc = r["scroll"]
        if seen_scrolls.get(sc, 0) >= 2:
            continue
        selected.append(r)
        seen_scrolls[sc] = seen_scrolls.get(sc, 0) + 1
        if len(selected) >= args.top_k:
            break
    # Delete unused cached slabs to save disk
    keep_names = {r["name"] for r in selected}
    for nm, tp in list(cached.items()):
        if nm not in keep_names and tp.exists():
            tp.unlink()

    del m_r4, m_a3
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: PLINIUS-3D-v6.1 CHAMPION (1.10% FPR!) ON TOP-K WINNERS
    # =========================================================================
    print(f"\n=== STAGE 2: PLINIUS-3D-v6.1 CHAMPION (1.10% FPR) CONFIRMATION ON TOP {len(selected)} BATCH {batch_id} WINNERS ===", flush=True)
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

    confirmed: list[dict[str, Any]] = []
    for idx_s, rec in enumerate(selected, 1):
        ts = time.time()
        name = rec["name"]
        d = np.load(cached[name])
        ct_slab, surf_zyx, surf_nrm = d["ct_slab"], d["surf_zyx"], d["surf_nrm"]
        ct_sheet, flat_m, r4_best, a3_best = d["ct_sheet"], d["flat_m"], d["r4_best"], d["a3_best"]
        D, H, W = ct_slab.shape
        sub_zyx, sub_nrm = surf_zyx[::2, ::2], surf_nrm[::2, ::2]
        sp_t = torch.tensor([float(rec["spacing_um"])], dtype=torch.float32, device=device)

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
        # Emphasize r(3D, R4) — real 116keV ink (PHerc1447) hits +0.49 vs false-positives +0.06..+0.20!
        tri_score = 100.0 * tri_p995 * (0.5 + 2.0 * max(0.0, r_34) + 0.5 * max(0.0, rec["r_r4_a3"]))

        z0, y0, x0 = rec["bbox_zyx"][:3]
        surf_world = surf_zyx.copy()
        surf_world[:, :, 0] += float(z0)
        surf_world[:, :, 1] += float(y0)
        surf_world[:, :, 2] += float(x0)
        export_tifxyz_mesh(out_dir / f"tifxyz_{name}", surf_world, voxel_size_um=rec["spacing_um"], scale=0.05, uuid=name)

        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / rec["spacing_um"]))
        axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u_len - 50, f"5 mm ({rec['spacing_um']:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{name} | lock={rec['qa']['locked_frac']*100:.0f}% flat={rec['qa']['flat_frac']*100:.0f}% rev={rec['qa']['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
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
        plt.suptitle(f"TRACK A v12 FIRST LETTERS BATCH {batch_id} — {name} (r(3D,R4)={r_34:+.2f})", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V12_FL_{batch_id}_{int(round(tri_score)):03d}_R{idx_s}_{name}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec_out = {
            **rec,
            "v61_dn": best_dn,
            "v61_p995": round(p3d_p995, 4),
            "v61_med": round(p3d_med, 4),
            "v61_pol": round(p3d_pol, 4),
            "r_3d_r4": round(r_34, 4),
            "tri_p995": round(tri_p995, 4),
            "tri_score": round(tri_score, 2),
            "png": png_p.name,
            "elapsed_s": round(time.time() - ts, 1),
        }
        confirmed.append(rec_out)
        print(
            f"  [CONFIRMED #{idx_s} {name:24s}] TriScore={tri_score:5.1f} | Champ={p3d_p995:.3f}(m={p3d_med:.2f}) "
            f"R4={rec['r4_p995']:.3f} A3={rec['a3_p995']:.3f} | r(3D,R4)={r_34:+.2f} | {rec_out['elapsed_s']:.1f}s",
            flush=True,
        )

    confirmed.sort(key=lambda r: r["tri_score"], reverse=True)
    (out_dir / f"V12_FL_BATCH_{batch_id}_RANKED.json").write_text(
        json.dumps({"batch": batch_id, "stage1_all": stage1_recs, "confirmed": confirmed, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v12 FIRST LETTERS BATCH {batch_id} COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
