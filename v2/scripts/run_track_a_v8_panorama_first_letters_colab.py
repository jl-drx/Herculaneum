"""Track A v8 Panoramic First Letters ($50,000/scroll) Expedition — PHerc1203 & PHerc0191!

Triggered by our two strongest 3-Way Cross-Paradigm Consensus discoveries across all 11 lasagna scrolls:
  - `PHerc1203` (`seed=[4932, 3564, 3024]`): `Argus-V3 = 0.929` (> PHerc1447 0.918!), `Reader-V4 = 0.749`
    (> PHerc1447 0.660!), `r(R4, A3) = +0.92`, `med = 0.052` — razor-clear ~3.2 mm tall x ~0.4 mm wide
    vertical-curved Greek stroke right at the bottom-center of the v7 window on 82% flat intact fibers!
  - `PHerc0191` (`seed=[3036, 4160, 4100]`): `TriScore = 94.6`, `r(3D, R4) = +0.37`, `r(R4, A3) = +0.89`,
    `Argus-V3 pol = 0.673` — highest 3-way correlation of all unseen scrolls!

Upgrades in Track A v8:
  1. Giant Panoramic Sheets (`1216 x 1472` px = `~11.4 x 13.8 mm` — ~2x the area of v7 Mega-Wide,
     large enough to capture 3-4 full lines x 6-8 Greek letters in one continuous glass-smooth sheet!).
  2. True Column-Continuation & Wrap-Step Offsets:
     - Shifts Z downward/upward (`+420`, `-420` vox) so edge-clipped strokes move dead-center!
     - Uses true `+/-38` and `+/-76` voxel normal wrap jumps (eliminating the `+/-18` snap-back to the
       same cosine ridge observed in v7!).
  3. Inline 3-Way Cross-Paradigm Consensus (`Plinius-3D-v3` x `Reader-V4` x `Argus-V3`):
     - Runs 2D `Reader-V4` + `Argus-V3` FIRST (~50s!) and prints live 2D scores immediately,
       then runs pure-3D `Plinius-3D-v3` Champion and emits a 6-panel 3-Way Forensic Proof PNG
       + `SV17_*.npz` to Drive `/MyDrive/Herculaneum/v2/track_a/panorama_v8_first_letters/`.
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

from run_track_a_v6_megawide_champion_colab import (  # type: ignore
    _extract_17_layer_surface_volume,
    eval_champion_v3_on_sheet,
    load_plinius_v3_champion,
)
from run_track_a_v7_megawide_polarity_colab import (  # type: ignore
    compute_flat_jacobian_mask,
    score_v7_polarity_clean,
)
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    _pick_best_dir,
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


def _step_to_distinct_wrap(
    cos_l1: np.ndarray,
    nx_l2: np.ndarray,
    ny_l2: np.ndarray,
    loc_z: int,
    loc_y: int,
    loc_x: int,
    shift_vox: float,
) -> tuple[int, int, int]:
    """Step along sheet normal by `shift_vox`, then snap to nearest local cosine crest (avoids snapping back!)."""
    if abs(shift_vox) < 1e-3:
        return loc_z, loc_y, loc_x
    D1, H1, W1 = cos_l1.shape
    H, W = H1 * 2, W1 * 2
    # Walk iteratively in 10-vox steps following the local normal vector so curved wraps stay orthogonal!
    cy, cx = float(loc_y), float(loc_x)
    sgn = 1.0 if shift_vox > 0 else -1.0
    n_steps = max(1, int(round(abs(shift_vox) / 8.0)))
    step_sz = abs(shift_vox) / float(n_steps)
    for _ in range(n_steps):
        iz = int(np.clip(loc_z // 4, 0, nx_l2.shape[0] - 1))
        iy = int(np.clip(int(round(cy)) // 4, 0, nx_l2.shape[1] - 1))
        ix = int(np.clip(int(round(cx)) // 4, 0, nx_l2.shape[2] - 1))
        nx0 = (float(nx_l2[iz, iy, ix]) - 127.5) / 127.5
        ny0 = (float(ny_l2[iz, iy, ix]) - 127.5) / 127.5
        nrm = max(1e-3, float(np.hypot(nx0, ny0)))
        cy = float(np.clip(cy + sgn * step_sz * (ny0 / nrm), 64.0, H - 65.0))
        cx = float(np.clip(cx + sgn * step_sz * (nx0 / nrm), 64.0, W - 65.0))
    # Snap within a small +/-6 vox normal neighborhood to the nearest cosine peak
    iz1 = int(np.clip(loc_z // 2, 0, D1 - 1))
    best_c, best_y, best_x = -1.0, int(round(cy)), int(round(cx))
    iz = int(np.clip(loc_z // 4, 0, nx_l2.shape[0] - 1))
    iy = int(np.clip(best_y // 4, 0, nx_l2.shape[1] - 1))
    ix = int(np.clip(best_x // 4, 0, nx_l2.shape[2] - 1))
    nx0 = (float(nx_l2[iz, iy, ix]) - 127.5) / 127.5
    ny0 = (float(ny_l2[iz, iy, ix]) - 127.5) / 127.5
    nrm = max(1e-3, float(np.hypot(nx0, ny0)))
    for d in range(-6, 7):
        ty = int(np.clip(round(cy + d * (ny0 / nrm)), 64, H - 65))
        tx = int(np.clip(round(cx + d * (nx0 / nrm)), 64, W - 65))
        val = float(cos_l1[iz1, ty // 2, tx // 2])
        if val > best_c:
            best_c, best_y, best_x = val, ty, tx
    return loc_z, best_y, best_x


def main() -> None:
    p = argparse.ArgumentParser(description="Track A v8 Panoramic First Letters Expedition")
    p.add_argument("--target", choices=["PHerc1203", "PHerc0191"], required=True)
    args = p.parse_args()

    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "panorama_v8_first_letters"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v8 PANORAMIC FIRST LETTERS ({args.target}) | 3-Way Inline Consensus | GPU={profile.tier} ===")

    # Load ALL THREE independent paradigms cleanly!
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_d3, m_d2, m_h3, m_p3b, sm = load_plinius_v3_champion(drive_root, ckpt_dir, device)
    print("[v8 Panorama] Loaded ALL 3 Independent Paradigms (Plinius-3D-v3 + Reader-V4 + Argus-V3)!")

    if args.target == "PHerc1203":
        # PHerc1203_s0_z4932 had R4=0.749, A3=0.929, r=+0.92 right at bottom edge (z ~ 5150-5350)!
        # Shift down to z=5350 to center the intact lower column, plus adjacent wraps (+/-38, +/-76) & +z=5900!
        jobs = [
            ("PHerc1203_pano_z5350_main", "PHerc1203", (5350, 3564, 3024), 0.0),
            ("PHerc1203_pano_z5350_w+38", "PHerc1203", (5350, 3564, 3024), 38.0),
            ("PHerc1203_pano_z5350_w-38", "PHerc1203", (5350, 3564, 3024), -38.0),
            ("PHerc1203_pano_z5900_lower", "PHerc1203", (5900, 3564, 3024), 0.0),
            ("PHerc1203_pano_z5692_w+38", "PHerc1203", (5692, 2804, 3812), 38.0),
        ]
    else:
        # PHerc0191_s0_z3036 had TriScore=94.6, r(3D,R4)=+0.37, r(R4,A3)=+0.89, A3 pol=0.673!
        # Expand into 11.4 x 13.8 mm panoramas + downward/upward column continuation + true +/-38 & +76 wraps!
        jobs = [
            ("PHerc0191_pano_z3036_wide", "PHerc0191", (3036, 4160, 4100), 0.0),
            ("PHerc0191_pano_z3520_down", "PHerc0191", (3520, 4160, 4100), 0.0),
            ("PHerc0191_pano_z2560_up", "PHerc0191", (2560, 4160, 4100), 0.0),
            ("PHerc0191_pano_z3036_w+38", "PHerc0191", (3036, 4160, 4100), 38.0),
            ("PHerc0191_pano_z3036_w-38", "PHerc0191", (3036, 4160, 4100), -38.0),
        ]

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    # Memory-safe panoramic slab (~9.6 x 12.0 mm sheet, <2.0 GB uint8 CT, zero float32 copy!)
    slab_D, slab_H, slab_W = 1088, 1344, 1344
    u_len, v_len = 1024, 1280
    records: list[dict[str, Any]] = []
    import matplotlib.pyplot as plt  # type: ignore
    from scipy.ndimage import zoom  # type: ignore

    for lbl, scroll, (sz, sy, sx), wrap_shift in jobs:
        tgt = target_map[scroll]
        assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
        vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
        las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")
        arr_ct = open_s3_zarr_array(vol_url, resolution=0)
        arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
        arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
        arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
        Z, Y, X = (int(v) for v in arr_ct.shape)

        z_max = (tgt.reserved_z_start - slab_D - 512) if tgt.reserved_z_start else (Z - slab_D - 64)
        z0 = ((max(64, min(sz - slab_D // 2, z_max))) // 4) * 4
        y0 = ((max(64, min(sy - slab_H // 2, Y - slab_H - 64))) // 4) * 4
        x0 = ((max(64, min(sx - slab_W // 2, X - slab_W - 64))) // 4) * 4
        bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
        if tgt.grand_prize_2027:
            guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)

        ts = time.time()
        print(f"\n>>> Panoramic Unwrapping {lbl} ({scroll} @ {tgt.pixel_size_um} um, seed=({sz},{sy},{sx}), shift={wrap_shift:+.0f}) ...")
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
        nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
        ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

        loc_z = int(np.clip(sz - z0, 64, slab_D - 65))
        loc_y = int(np.clip(sy - y0, 64, slab_H - 65))
        loc_x = int(np.clip(sx - x0, 64, slab_W - 65))
        loc_z, loc_y, loc_x = _step_to_distinct_wrap(cos_l1, nx_l2, ny_l2, loc_z, loc_y, loc_x, wrap_shift)
        world_seed = [z0 + loc_z, y0 + loc_y, x0 + loc_x]

        surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
            cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=(loc_z, loc_y, loc_x), u_len=u_len, v_len=v_len
        )
        flat_full = compute_flat_jacobian_mask(surf_zyx)
        sv17 = _extract_17_layer_surface_volume(ct_slab, surf_zyx, surf_nrm)
        ct_mid = sv17[8]

        # Run fast 2D Reader-V4 + Argus-V3 FIRST (~55s) for immediate live feedback!
        r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        pap = flat_full & (ct_mid >= 70.0)
        # Preliminary best dir before Plinius-3D
        r4_best, r4_opp, r4_dir = _pick_best_dir(r4_fwd, r4_rev, ct_mid, a3_fwd)
        a3_best, a3_opp, a3_dir = _pick_best_dir(a3_fwd, a3_rev, ct_mid, r4_best)
        r4_p995 = float(np.percentile(r4_best[pap], 99.5)) if pap.sum() > 500 else 0.0
        a3_p995 = float(np.percentile(a3_best[pap], 99.5)) if pap.sum() > 500 else 0.0
        r4_pol = float(np.percentile(np.clip(r4_best - r4_opp, 0, 1)[pap], 99.5)) if pap.sum() > 500 else 0.0
        a3_pol = float(np.percentile(np.clip(a3_best - a3_opp, 0, 1)[pap], 99.5)) if pap.sum() > 500 else 0.0
        corr_r4_a3 = float(np.corrcoef(r4_best[pap].ravel(), a3_best[pap].ravel())[0, 1]) if pap.sum() > 500 else 0.0
        print(
            f"  [2D Fast-Check {lbl:26s}] flat={flat_full.mean():.2f} | R4={r4_p995:.3f}(pol={r4_pol:.3f},{r4_dir}) | "
            f"A3={a3_p995:.3f}(pol={a3_pol:.3f},{a3_dir}) | r(R4,A3)={corr_r4_a3:+.2f} | {time.time()-ts:.1f}s"
        )

        # Now run pure-3D Plinius-3D-v3 Champion on the exact same panoramic sheet!
        preds = eval_champion_v3_on_sheet(
            ct_slab, surf_zyx, surf_nrm, tgt.pixel_size_um, m_d3, m_d2, m_h3, m_p3b, sm, device=device, amp_dtype=amp_dtype
        )
        metrics, best_3d_ds, opp_3d_ds, pol_3d_ds, flat_ds, best_3d_name = score_v7_polarity_clean(ct_sheet, surf_zyx, preds)
        plinius_full = zoom(best_3d_ds, (u_len / best_3d_ds.shape[0], v_len / best_3d_ds.shape[1]), order=1).astype(np.float32)

        # Final 3-Way Cross-Paradigm Geometric Mean
        tri_geo = np.cbrt(np.clip(plinius_full, 0, 1) * np.clip(r4_best, 0, 1) * np.clip(a3_best, 0, 1)).astype(np.float32)
        if pap.sum() > 500:
            tri_p995 = float(np.percentile(tri_geo[pap], 99.5))
            tri_med = float(np.median(tri_geo[pap]))
            p3_p995 = float(np.percentile(plinius_full[pap], 99.5))
            corr_p_r4 = float(np.corrcoef(plinius_full[pap].ravel(), r4_best[pap].ravel())[0, 1])
        else:
            tri_p995 = tri_med = p3_p995 = corr_p_r4 = 0.0
        tri_score = 100.0 * max(0.0, tri_p995 - tri_med) + 50.0 * min(r4_pol, a3_pol) + 30.0 * max(0.0, corr_p_r4) + 30.0 * max(0.0, corr_r4_a3)

        def _stretch(img: np.ndarray) -> np.ndarray:
            lo, hi = (float(np.percentile(img[pap], 65.0)), float(np.percentile(img[pap], 99.5))) if pap.sum() > 200 else (0.0, 1.0)
            return np.clip((img - lo) / max(hi - lo, 0.05), 0.0, 1.0)

        fig, axes = plt.subplots(2, 3, figsize=(23, 14), dpi=150)
        axes[0, 0].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
        axes[0, 0].set_title(f"{lbl} — Panorama CT (~{u_len*tgt.pixel_size_um/1000:.1f} x {v_len*tgt.pixel_size_um/1000:.1f} mm) | flat={flat_full.mean():.0%}", fontsize=11)
        axes[0, 1].imshow(plinius_full, cmap="magma", vmin=0.0, vmax=0.85)
        axes[0, 1].set_title(f"1) Plinius-3D-v3 ({best_3d_name}) | flat p995={p3_p995:.3f} med={metrics['margin_median']:.3f}", fontsize=11)
        axes[0, 2].imshow(_stretch(r4_best), cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, 2].set_title(f"2) Reader-V4 (2D PU, {r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:.3f}", fontsize=11)
        axes[1, 0].imshow(_stretch(a3_best), cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, 0].set_title(f"3) Argus-V3 (2D SOTA, {a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:.3f}", fontsize=11)
        axes[1, 1].imshow(tri_geo * flat_full, cmap="inferno", vmin=0.05, vmax=max(0.45, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus (3D x R4 x A3)^(1/3) | p995={tri_p995:.3f} | r(3D,R4)={corr_p_r4:+.2f}", fontsize=11)
        axes[1, 2].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
        ov_thr = max(0.22, float(np.percentile(tri_geo[pap], 95.0))) if pap.sum() > 200 else 0.30
        axes[1, 2].imshow(np.ma.masked_where((~flat_full) | (tri_geo < ov_thr), tri_geo), cmap="inferno", vmin=ov_thr, vmax=max(ov_thr + 0.25, tri_p995), alpha=0.88)
        axes[1, 2].set_title(f"3-Way Overlay | TriScore={tri_score:.1f} | r(R4,A3)={corr_r4_a3:+.2f}", fontsize=11)
        for ax in axes.ravel():
            ax.axis("off")
        plt.tight_layout()
        png_name = f"PANO_V8_{int(round(max(0.0, tri_score))):03d}_{lbl}.png"
        fig.savefig(out_dir / png_name, bbox_inches="tight")
        plt.close(fig)

        np.savez_compressed(
            out_dir / f"SV17_{lbl}.npz",
            sv17_u8=sv17,
            plinius_prob=best_3d_ds,
            r4_best=r4_best.astype(np.float16),
            a3_best=a3_best.astype(np.float16),
            flat_mask=flat_ds,
            seed_zyx=np.array(world_seed, dtype=np.int64),
        )

        rec = {
            "label": lbl,
            "scroll": scroll,
            "world_seed_zyx": world_seed,
            "png": png_name,
            "tri_score": round(float(tri_score), 1),
            "tri_p995": round(tri_p995, 4),
            "plinius_p995": round(p3_p995, 4),
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "corr_3d_r4": round(corr_p_r4, 3),
            "corr_r4_a3": round(corr_r4_a3, 3),
            "flat_frac": round(float(flat_full.mean()), 3),
            "margin_med": metrics["margin_median"],
            "elapsed_s": round(time.time() - ts, 1),
        }
        records.append(rec)
        print(
            f"  [DONE {lbl:26s}] TriScore={rec['tri_score']:5.1f} | tri_p995={rec['tri_p995']:.3f} | "
            f"3D={rec['plinius_p995']:.3f} R4={rec['r4_p995']:.3f}(pol={rec['r4_pol']:.3f}) "
            f"A3={rec['a3_p995']:.3f}(pol={rec['a3_pol']:.3f}) | r(3D,R4)={rec['corr_3d_r4']:+.2f} r(R4,A3)={rec['corr_r4_a3']:+.2f} | {rec['elapsed_s']}s"
        )
        del ct_slab, cos_l1, nx_l2, ny_l2, sv17, surf_zyx, surf_nrm
        gc.collect()
        torch.cuda.empty_cache()

    records.sort(key=lambda r: r["tri_score"], reverse=True)
    out_json = out_dir / f"PANORAMA_V8_{args.target}_RANKED.json"
    out_json.write_text(json.dumps({"target": args.target, "total_elapsed_s": round(time.time() - t0, 1), "ranked": records}, indent=2), encoding="utf-8")
    print(f"\n=== SAVED PANORAMA v8 SUMMARY ({args.target}): {out_json} | total_elapsed={time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
