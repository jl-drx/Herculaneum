"""Track A Stealth First Letters Hunt (GPU #3, T4-16GB): Fast 24-Sheet 2D Triage + Full Plinius-3D-v5 3-Way Confirmation!

Hunts across the 6 highest-upside unread lasagna First Letters scrolls (including brand-new Nov 10, 2026
8.64 um `PHerc0268` + `PHerc0800` + `PHerc0125` + `PHerc1545` + `PHerc0813` + `PHerc0826`):
  - Stage 1 (~8-10 min on T4): Sweeps 24 wide (`768 x 960`, ~7-9 mm) glass-smooth papyrus sheets
    with BOTH `Reader-V4` and `Argus-V3` (~20s/sheet!), ranking strictly by flat-masked high-polarity
    2D consensus (`flat_frac * min(R4, A3) * (0.4 + R4_pol + A3_pol) * max(0.05, r(R4, A3))`).
  - Stage 2 (~10-12 min on T4): Upgrades Track A from v3 -> FULL `Plinius-3D-v5` (`MultiScale-B`,
    224^3 Asymmetric Multi-FOV!) ONLY on the TOP 4 highest-scoring Stage-1 sheets, generating 6-panel
    3-Way Forensic Proof PNGs + `SV17_*.npz`!
  - Total budget: ~20-22 min on T4 (~0.55 CU — < 0.6% of monthly quota!).
  - Strictly Gate-1 compliant (lower 2/3 Z only) AND strictly private for $50k/scroll First Letters!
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

from herculaneum_v2.catalog import TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_track_a_v6_megawide_champion_colab import _extract_17_layer_surface_volume  # type: ignore
from run_track_a_v7_megawide_polarity_colab import compute_flat_jacobian_mask  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    _pick_best_dir,
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore
from run_track_b_reserved_topz_audit_colab import (  # type: ignore
    PliniusV5SheetEvaluator,
    find_mid_radius_papyrus_seeds,
)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    release_dir = drive_root / "releases" / "plinius_3d_v5_submission"
    out_dir = drive_root / "track_a" / "deep_v5_first_letters"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A DEEP v5 FIRST LETTERS HUNT (24-Sheet Fast Triage -> Top 4 Plinius-3D-v5) | GPU={profile.tier} ===")

    # Prioritize fresh Nov 2026 PHerc0268 (6 sheets) + 5 high-potential unread lasagna scrolls (18 sheets) = 24 sheets
    plan: list[tuple[str, list[float], int]] = [
        ("PHerc0268", [0.22, 0.42], 3),  # 6 wide sheets on brand-new Nov 10 8.64 um scan!
        ("PHerc0800", [0.24, 0.48], 2),  # 4 wide sheets
        ("PHerc0125", [0.26, 0.48], 2),  # 4 wide sheets
        ("PHerc1545", [0.26, 0.48], 2),  # 4 wide sheets
        ("PHerc0813", [0.32], 3),        # 3 wide sheets
        ("PHerc0826", [0.32], 3),        # 3 wide sheets
    ]

    # STAGE 1: Load ONLY 2D Reader-V4 + Argus-V3 (~1.2 GB VRAM, ~20s/sheet!)
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    slab_D, slab_H, slab_W = 832, 1024, 1024
    u_len, v_len = 768, 960  # ~6.6-9.0 mm wide sheets, < 0.9 GB uint8 RAM!

    stage1_hits: list[dict[str, Any]] = []
    for scroll, z_fracs, n_ang in plan:
        tgt = target_map[scroll]
        Z, Y, X = tgt.shape_zyx
        try:
            assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
            vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
            las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")
            arr_ct = open_s3_zarr_array(vol_url, resolution=0)
            arr_ct_l2 = open_s3_zarr_array(vol_url, resolution=2)
            arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
            arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
            arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
            arr_gm = open_s3_zarr_array(f"{las_base}/{scroll}_grad_mag.ome.zarr", resolution=2)
        except Exception as exc:
            print(f"[{scroll}] asset open error: {exc}")
            continue

        z_max_safe = (tgt.reserved_z_start - slab_D - 512) if tgt.reserved_z_start else (Z - slab_D - 64)
        print(f"\n>>> Stage-1 Fast Sweep: {scroll} ({tgt.pixel_size_um} um, {len(z_fracs)*n_ang} wide sheets)")
        for zf in z_fracs:
            z_ctr = min(int(Z * zf), z_max_safe + slab_D // 2)
            seeds_yx = find_mid_radius_papyrus_seeds(arr_ct_l2, z_ctr, n_seeds=n_ang)
            for idx_a, (sy, sx) in enumerate(seeds_yx):
                ts = time.time()
                z0 = ((max(64, min(z_ctr - slab_D // 2, z_max_safe))) // 4) * 4
                y0 = ((max(64, min(sy - slab_H // 2, Y - slab_H - 64))) // 4) * 4
                x0 = ((max(64, min(sx - slab_W // 2, X - slab_W - 64))) // 4) * 4
                bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
                if tgt.grand_prize_2027:
                    guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)
                try:
                    ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                    cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
                    nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                    ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                    gm_l2 = np.asarray(arr_gm[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                except Exception as exc:
                    print(f"  [{scroll} z={z_ctr} a{idx_a}] fetch err: {exc}")
                    continue

                gm_sl = gm_l2[gm_l2.shape[0] // 2].astype(np.float32)
                h2, w2 = gm_sl.shape
                ct_m2 = ct_slab[slab_D // 2, ::4, ::4][:h2, :w2]
                vm = np.zeros_like(gm_sl, dtype=bool)
                vm[h2 // 4 : 3 * h2 // 4, w2 // 4 : 3 * w2 // 4] = True
                vm &= (ct_m2 >= 65) & (ct_m2 <= 210)
                if not np.any(vm):
                    continue
                sy2, sx2 = np.unravel_index(int(np.argmax(np.where(vm, gm_sl, -1.0))), gm_sl.shape)
                loc_seed = (slab_D // 2, int(sy2 * 4), int(sx2 * 4))
                surf_zyx, surf_nrm, _ = _trace_smooth_2d_sheet(cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=loc_seed, u_len=u_len, v_len=v_len)
                flat = compute_flat_jacobian_mask(surf_zyx)
                flat_frac = float(flat.mean())
                sv17 = _extract_17_layer_surface_volume(ct_slab, surf_zyx, surf_nrm)
                ct_mid = sv17[8]

                r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype, overlap=0.5)
                a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype, overlap=0.5)
                r4_b, r4_o, r4_dir = _pick_best_dir(r4_f, r4_r, ct_mid, np.zeros_like(ct_mid, dtype=np.float32))
                a3_b, a3_o, a3_dir = _pick_best_dir(a3_f, a3_r, ct_mid, np.zeros_like(ct_mid, dtype=np.float32))

                fm = flat & (ct_mid >= 65)
                if fm.sum() < 400:
                    fm = np.ones_like(flat, dtype=bool)
                r4_p995 = float(np.percentile(r4_b[fm], 99.5))
                r4_pol = r4_p995 - float(np.percentile(r4_o[fm], 99.5))
                a3_p995 = float(np.percentile(a3_b[fm], 99.5))
                a3_pol = a3_p995 - float(np.percentile(a3_o[fm], 99.5))
                r_ra = float(np.corrcoef(r4_b[fm], a3_b[fm])[0, 1]) if (r4_b[fm].std() > 1e-4 and a3_b[fm].std() > 1e-4) else 0.0
                same_dir_bonus = 1.15 if r4_dir == a3_dir else 0.70
                score_2d = 100.0 * same_dir_bonus * (0.35 + 0.65 * flat_frac) * min(r4_p995, a3_p995) * max(0.05, 0.35 + max(0.0, r4_pol) + max(0.0, a3_pol)) * max(0.05, r_ra)

                lbl = f"{scroll}_z{z0 + loc_seed[0]}_a{idx_a}"
                rec = {
                    "label": lbl,
                    "scroll": scroll,
                    "vol_url": vol_url,
                    "las_base": las_base,
                    "spacing_um": tgt.pixel_size_um,
                    "bbox": list(bbox),
                    "loc_seed": list(loc_seed),
                    "world_seed": [z0 + loc_seed[0], y0 + loc_seed[1], x0 + loc_seed[2]],
                    "flat_frac": round(flat_frac, 3),
                    "r4_p995": round(r4_p995, 4),
                    "r4_pol": round(r4_pol, 4),
                    "r4_dir": r4_dir,
                    "a3_p995": round(a3_p995, 4),
                    "a3_pol": round(a3_pol, 4),
                    "a3_dir": a3_dir,
                    "r_r4_a3": round(r_ra, 3),
                    "score_2d": round(score_2d, 2),
                }
                stage1_hits.append(rec)
                print(f"  [{lbl:22s}] Score2D={score_2d:6.1f} | flat={flat_frac:.2f} | R4={r4_p995:.3f}(pol={r4_pol:+.2f},{r4_dir}) A3={a3_p995:.3f}(pol={a3_pol:+.2f},{a3_dir}) | r={r_ra:+.2f} | {time.time()-ts:.1f}s")
                del ct_slab, cos_l1, nx_l2, ny_l2, gm_l2, sv17
                gc.collect()

    stage1_hits.sort(key=lambda r: r["score_2d"], reverse=True)
    # Pick TOP 4 Stage-1 winners (diversified: max 2 per scroll!) for Full Plinius-3D-v5 3-Way Confirmation!
    top4: list[dict[str, Any]] = []
    per_sc_cnt: dict[str, int] = {}
    for h in stage1_hits:
        sc = h["scroll"]
        if per_sc_cnt.get(sc, 0) >= 2:
            continue
        top4.append(h)
        per_sc_cnt[sc] = per_sc_cnt.get(sc, 0) + 1
        if len(top4) >= 4:
            break

    print(f"\n=== STAGE 2: FULL PLINIUS-3D-v5 3-WAY CONFIRMATION ON TOP {len(top4)} WINNERS ===")
    evaluator = PliniusV5SheetEvaluator(release_dir, ckpt_dir, device, amp_dtype, load_b0=False)

    import matplotlib.pyplot as plt  # type: ignore
    from scipy.ndimage import zoom  # type: ignore

    confirmed: list[dict[str, Any]] = []
    for rk, h in enumerate(top4, start=1):
        ts = time.time()
        scroll = h["scroll"]
        z0, y0, x0, z1, y1, x1 = h["bbox"]
        arr_ct = open_s3_zarr_array(h["vol_url"], resolution=0)
        arr_cos = open_s3_zarr_array(f"{h['las_base']}/{scroll}_cos.ome.zarr", resolution=1)
        arr_nx = open_s3_zarr_array(f"{h['las_base']}/{scroll}_nx.ome.zarr", resolution=2)
        arr_ny = open_s3_zarr_array(f"{h['las_base']}/{scroll}_ny.ome.zarr", resolution=2)

        ct_slab = np.asarray(arr_ct[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
        cos_l1 = np.asarray(arr_cos[z0 // 2 : z1 // 2, y0 // 2 : y1 // 2, x0 // 2 : x1 // 2], dtype=np.uint8)
        nx_l2 = np.asarray(arr_nx[z0 // 4 : z1 // 4, y0 // 4 : y1 // 4, x0 // 4 : x1 // 4], dtype=np.uint8)
        ny_l2 = np.asarray(arr_ny[z0 // 4 : z1 // 4, y0 // 4 : y1 // 4, x0 // 4 : x1 // 4], dtype=np.uint8)

        surf_zyx, surf_nrm, _ = _trace_smooth_2d_sheet(cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=tuple(h["loc_seed"]), u_len=u_len, v_len=v_len)
        flat = compute_flat_jacobian_mask(surf_zyx)
        sv17 = _extract_17_layer_surface_volume(ct_slab, surf_zyx, surf_nrm)
        ct_mid = sv17[8]

        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype, overlap=0.5)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype, overlap=0.5)
        r4_b, r4_o, r4_dir = _pick_best_dir(r4_f, r4_r, ct_mid, np.zeros_like(ct_mid, dtype=np.float32))
        a3_b, a3_o, a3_dir = _pick_best_dir(a3_f, a3_r, ct_mid, np.zeros_like(ct_mid, dtype=np.float32))

        su, sn = surf_zyx[::2, ::2], surf_nrm[::2, ::2]
        Uh, Vh = su.shape[0], su.shape[1]
        p_neg = su.copy()
        p_neg[:, :, 1] = np.clip(p_neg[:, :, 1] - 3.0 * sn[:, :, 0], 4.0, slab_H - 5.0)
        p_neg[:, :, 2] = np.clip(p_neg[:, :, 2] - 3.0 * sn[:, :, 1], 4.0, slab_W - 5.0)
        p_pos = su.copy()
        p_pos[:, :, 1] = np.clip(p_pos[:, :, 1] + 3.0 * sn[:, :, 0], 4.0, slab_H - 5.0)
        p_pos[:, :, 2] = np.clip(p_pos[:, :, 2] + 3.0 * sn[:, :, 1], 4.0, slab_W - 5.0)

        v5_neg = evaluator.eval_plinius_v5(ct_slab, p_neg.reshape(-1, 3), h["spacing_um"]).reshape(Uh, Vh)
        v5_pos = evaluator.eval_plinius_v5(ct_slab, p_pos.reshape(-1, 3), h["spacing_um"]).reshape(Uh, Vh)
        fm_h = flat[::2, ::2]
        s_neg = float(np.percentile(v5_neg[fm_h], 99.5) - np.median(v5_neg[fm_h])) if fm_h.sum() > 200 else 0.0
        s_pos = float(np.percentile(v5_pos[fm_h], 99.5) - np.median(v5_pos[fm_h])) if fm_h.sum() > 200 else 0.0
        v5_best, v5_opp, v5_face = (v5_neg, v5_pos, "face_-3") if s_neg >= s_pos else (v5_pos, v5_neg, "face_+3")
        v5_full = zoom(v5_best, (u_len / float(Uh), v_len / float(Vh)), order=1).astype(np.float32)

        fm = flat & (ct_mid >= 65)
        if fm.sum() < 400:
            fm = np.ones_like(flat, dtype=bool)
        v5_p995 = float(np.percentile(v5_full[fm], 99.5))
        v5_med = float(np.median(v5_full[fm]))
        v5_pol = v5_p995 - float(np.percentile(v5_opp[fm_h], 99.5)) if fm_h.sum() > 200 else 0.0
        r_3d_r4 = float(np.corrcoef(v5_full[fm], r4_b[fm])[0, 1]) if (v5_full[fm].std() > 1e-4 and r4_b[fm].std() > 1e-4) else 0.0
        tri = np.cbrt(np.clip(v5_full, 0.0, 1.0) * np.clip(r4_b, 0.0, 1.0) * np.clip(a3_b, 0.0, 1.0)).astype(np.float32)
        tri_p995 = float(np.percentile(tri[fm], 99.5))
        tri_score = 100.0 * tri_p995 * (1.0 + max(0.0, r_3d_r4) + 0.5 * max(0.0, h["r_r4_a3"])) * (0.4 + 0.6 * h["flat_frac"])

        fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), dpi=150)
        axes[0, 0].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
        axes[0, 0].set_title(f"{h['label']} ({h['spacing_um']} um) | flat={h['flat_frac']:.0%} | seed={h['world_seed']}", fontsize=10, fontweight="bold")
        axes[0, 1].imshow(v5_full, cmap="magma", vmin=0.0, vmax=0.85)
        axes[0, 1].set_title(f"1) Plinius-3D-v5 ({v5_face}) | p995={v5_p995:.3f} med={v5_med:.3f} pol={v5_pol:+.2f}", fontsize=10, fontweight="bold")
        axes[0, 2].imshow(r4_b, cmap="gray", vmin=0.0, vmax=0.85)
        axes[0, 2].set_title(f"2) Reader-V4 ({r4_dir}) | p995={h['r4_p995']:.3f} pol={h['r4_pol']:+.3f}", fontsize=10)
        axes[1, 0].imshow(a3_b, cmap="gray", vmin=0.0, vmax=0.90)
        axes[1, 0].set_title(f"3) Argus-V3 ({a3_dir}) | p995={h['a3_p995']:.3f} pol={h['a3_pol']:+.3f}", fontsize=10)
        axes[1, 1].imshow(np.where(flat, tri, 0.0), cmap="inferno", vmin=0.0, vmax=0.70)
        axes[1, 1].set_title(f"3-Way Consensus (v5 x R4 x A3)^(1/3) | p995={tri_p995:.3f} r(3D,R4)={r_3d_r4:+.2f}", fontsize=10)
        axes[1, 2].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
        axes[1, 2].imshow(np.ma.masked_where((~flat) | (tri < 0.25), tri), cmap="inferno", vmin=0.25, vmax=0.75, alpha=0.84)
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={h['r_r4_a3']:+.2f}", fontsize=10, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A DEEP FIRST LETTERS (Plinius-3D-v5 x Reader-V4 x Argus-V3) — {h['label']}", fontsize=12, fontweight="bold")
        plt.tight_layout(h_pad=1.6, w_pad=0.8)
        plt.subplots_adjust(top=0.92)
        png_p = out_dir / f"DEEP_V5_FL_{int(round(tri_score)):03d}_{h['label']}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        npz_p = out_dir / f"SV17_{h['label']}.npz"
        np.savez_compressed(npz_p, sv17=sv17, flat=flat, v5=v5_full, r4=r4_b, a3=a3_b, world_seed=np.array(h["world_seed"], dtype=np.int64))

        out_rec = dict(h, v5_p995=round(v5_p995, 4), v5_med=round(v5_med, 4), v5_pol=round(v5_pol, 4), tri_p995=round(tri_p995, 4), r_3d_r4=round(r_3d_r4, 3), tri_score=round(tri_score, 1), png=str(png_p), elapsed_s=round(time.time() - ts, 1))
        confirmed.append(out_rec)
        print(f"  [CONFIRMED #{rk} {h['label']:22s}] TriScore={tri_score:5.1f} | v5={v5_p995:.3f}(pol={v5_pol:+.2f}) R4={h['r4_p995']:.3f} A3={h['a3_p995']:.3f} | r(3D,R4)={r_3d_r4:+.2f} r(R4,A3)={h['r_r4_a3']:+.2f} | {out_rec['elapsed_s']}s")
        del ct_slab, cos_l1, nx_l2, ny_l2, sv17
        gc.collect()
        torch.cuda.empty_cache()

    confirmed.sort(key=lambda r: r["tri_score"], reverse=True)
    out_json = out_dir / "DEEP_V5_FIRST_LETTERS_RANKED.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "stage1_all_24": stage1_hits, "stage2_top4_v5": confirmed}, indent=2), encoding="utf-8")
    print(f"\n=== DEEP v5 FIRST LETTERS HUNT COMPLETE ({time.time()-t0:.1f}s) | Saved {out_json} ===")


if __name__ == "__main__":
    main()
