"""Track A v7 (Account #2): Polarity-Clean Mega-Wide (~7.8 x 10.2 mm) Hunt on Top High-Polarity Hits!

Major v7 scientific upgrades discovered from v6 visual audits:
  1. Jacobian Stretch & Fold Mask (`flat_mask`): computes `||dS/du|| < 2.2`, `||dS/dv|| < 2.2`,
     and non-reversing tangents (`dot(dS_prev, dS_next) > 0.2`) directly on `surf_zyx` so stretched
     edges and mirror folds (like PHerc1218 top-left / PHerc0358 crease) can NEVER inflate scores!
  2. Strict Recto-vs-Verso Polarity Contrast (`polarity_map = clip(face_best - face_opp, 0, 1) * flat_mask`):
     Real Herculaneum ink (validated on PHerc1447 positive control, spread=0.079) sits strictly on ONE
     side of the papyrus sheet, whereas cracks, folds, and seams fire symmetrically on BOTH faces and
     cancel to zero under `face_best - face_opp`!
  3. Targets our highest-polarity flat-sheet discoveries from 100% lasagna scroll coverage:
     - PHerc0191_s0_z3036 (`[3036, 4160, 4100]`, spread=0.092, crisp geometric hit!) + w+18 / w-18 wraps
     - PHerc0257_s0_z3016 (`[3016, 4268, 4284]`, spread=0.094, highest polarity of all 80 sheets!) + w+18 / w-18 wraps
     - PHerc1203_s0_z4932 (`[4932, 3564, 3024]`, med=0.063, spread=0.082, pitch-black background!)
     - PHerc0191_s2_z6072 (`[6072, 4504, 3676]`, spread=0.072, clean horizontal band!)
  4. Saves 4-panel forensic proof sheets + full 17-slice `SV17_*.npz` surface stacks to Drive
     `/MyDrive/Herculaneum/v2/track_a/megawide_v7_polarity/` for independent 2D `reader-v4`/`argus-v3` cross-check!
"""
from __future__ import annotations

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
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


def compute_flat_jacobian_mask(surf_zyx: np.ndarray, *, max_step: float = 2.2, border_px: int = 16) -> np.ndarray:
    """Return boolean mask [U, V] True ONLY on smooth, unstretched, non-folded interior papyrus."""
    from scipy.ndimage import binary_erosion  # type: ignore

    U, V, _ = surf_zyx.shape
    dsu = np.diff(surf_zyx, axis=0, prepend=surf_zyx[:1, :, :])
    dsv = np.diff(surf_zyx, axis=1, prepend=surf_zyx[:, :1, :])
    nu = np.linalg.norm(dsu, axis=-1)
    nv = np.linalg.norm(dsv, axis=-1)

    # Detect U-turn / mirror folds where adjacent step vectors reverse direction
    u_unit = dsu / np.maximum(nu[..., None], 1e-6)
    v_unit = dsv / np.maximum(nv[..., None], 1e-6)
    dot_u = np.ones((U, V), dtype=np.float32)
    dot_v = np.ones((U, V), dtype=np.float32)
    dot_u[1:, :] = np.sum(u_unit[1:, :] * u_unit[:-1, :], axis=-1)
    dot_v[:, 1:] = np.sum(v_unit[:, 1:] * v_unit[:, :-1], axis=-1)

    valid = (nu < max_step) & (nv < max_step) & (dot_u > 0.25) & (dot_v > 0.25)
    valid[:border_px, :] = False
    valid[-border_px:, :] = False
    valid[:, :border_px] = False
    valid[:, -border_px:] = False
    # Erode slightly to stay clear of fold/tear boundaries
    valid = binary_erosion(valid, iterations=4)
    return valid


def score_v7_polarity_clean(
    ct_sheet: np.ndarray,
    surf_zyx: np.ndarray,
    preds: dict[str, np.ndarray],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Stretch-free, fold-free, recto-vs-verso polarity-gated Track A score."""
    from scipy.ndimage import label as cc_label  # type: ignore

    flat_full = compute_flat_jacobian_mask(surf_zyx)
    flat_ds = flat_full[::2, ::2]
    ct_ds = ct_sheet[::2, ::2]
    pap = flat_ds & (ct_ds >= 70.0)
    flat_frac = float(flat_ds.mean())
    pap_frac = float(pap.mean())

    f_neg = preds["trio_neg3"]
    f_mid = preds["trio_0"]
    f_pos = preds["trio_pos3"]

    # Pick winning face by flat-interior polarity contrast!
    pol_neg = np.clip(f_neg - f_pos, 0.0, 1.0)
    pol_pos = np.clip(f_pos - f_neg, 0.0, 1.0)
    if pap.sum() > 200:
        q_neg = float(np.percentile(pol_neg[pap], 99.5))
        q_pos = float(np.percentile(pol_pos[pap], 99.5))
        p_neg = float(np.percentile(f_neg[pap], 99.5))
        p_mid = float(np.percentile(f_mid[pap], 99.5))
        p_pos = float(np.percentile(f_pos[pap], 99.5))
    else:
        q_neg = q_pos = p_neg = p_mid = p_pos = 0.0

    if q_neg >= q_pos:
        best_name, best_map, opp_map, pol_map = "face_-3", f_neg, f_pos, pol_neg
        pol_p995 = q_neg
        best_p995 = p_neg
    else:
        best_name, best_map, opp_map, pol_map = "face_+3", f_pos, f_neg, pol_pos
        pol_p995 = q_pos
        best_p995 = p_pos

    # If mid face beats both outer faces strongly, record it too
    if p_mid > max(p_neg, p_pos) + 0.08:
        best_map_vis = f_mid
        best_name = f"face_0(pol={best_name})"
        best_p995 = p_mid
    else:
        best_map_vis = best_map

    med = float(np.median(best_map_vis[pap])) if pap.sum() > 200 else 0.5
    pol_clean = pol_map * flat_ds.astype(np.float32)

    # Letter-sized clusters that are BOTH high-probability AND strictly one-sided on flat papyrus!
    ink_mask = pap & (best_map_vis >= 0.32) & (pol_map >= 0.10)
    cc_arr, n_raw = cc_label(ink_mask)
    cc_sizes = np.bincount(cc_arr.ravel())[1:] if n_raw > 0 else np.array([], dtype=np.int64)
    letter_cc = int(np.sum((cc_sizes >= 18) & (cc_sizes <= 1200)))
    pol_area = float(ink_mask.sum()) / max(1.0, float(pap.sum()))

    # Calibrated score: rewards sharp one-sided polarity peaks + dark background + multiple letter-scale clusters
    margin_contrast = max(0.0, best_p995 - med)
    pol_score = (
        110.0 * pol_p995
        + 60.0 * margin_contrast
        + 1.5 * min(letter_cc, 25)
        - 80.0 * max(0.0, med - 0.12)
    ) * min(1.0, pap_frac / 0.55)

    metrics = {
        "polarity_score": round(float(pol_score), 1),
        "pol_p995": round(pol_p995, 4),
        "best_p995": round(best_p995, 4),
        "p995_neg3": round(p_neg, 4),
        "p995_mid0": round(p_mid, 4),
        "p995_pos3": round(p_pos, 4),
        "margin_median": round(med, 4),
        "flat_frac": round(flat_frac, 3),
        "papyrus_frac": round(pap_frac, 3),
        "pol_letter_cc": letter_cc,
        "pol_area_frac": round(pol_area, 5),
    }
    return metrics, best_map_vis, opp_map, pol_clean, flat_ds, best_name


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "megawide_v7_polarity"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v7 POLARITY-CLEAN MEGA-WIDE HUNT (Plinius-3D-v3 Champion-D 0.860 AP) | GPU={profile.tier} ===")

    m_d3, m_d2, m_h3, m_p3b, sm = load_plinius_v3_champion(drive_root, ckpt_dir, device)
    print("[Plinius-3D-v3] Loaded Champion-D Ensemble cleanly!")

    jobs: list[tuple[str, str, tuple[int, int, int], float]] = [
        ("PHerc0191_s0_z3036", "PHerc0191", (3036, 4160, 4100), 0.0),
        ("PHerc0191_s0_z3036_w+18", "PHerc0191", (3036, 4160, 4100), 18.0),
        ("PHerc0191_s0_z3036_w-18", "PHerc0191", (3036, 4160, 4100), -18.0),
        ("PHerc0257_s0_z3016", "PHerc0257", (3016, 4268, 4284), 0.0),
        ("PHerc0257_s0_z3016_w+18", "PHerc0257", (3016, 4268, 4284), 18.0),
        ("PHerc0257_s0_z3016_w-18", "PHerc0257", (3016, 4268, 4284), -18.0),
        ("PHerc1203_s0_z4932", "PHerc1203", (4932, 3564, 3024), 0.0),
        ("PHerc0191_s2_z6072", "PHerc0191", (6072, 4504, 3676), 0.0),
    ]

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    slab_D, slab_H, slab_W = 896, 1216, 1216
    u_len, v_len = 832, 1088
    records: list[dict[str, Any]] = []
    import matplotlib.pyplot as plt  # type: ignore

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
        print(f"\n>>> Mega-Wide v7 Polarity Unwrapping {lbl} ({scroll} @ {tgt.pixel_size_um} um, seed=({sz},{sy},{sx}), shift={wrap_shift:+.0f}) ...")
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
        nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
        ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

        loc_z = int(np.clip(sz - z0, 64, slab_D - 65))
        loc_y = int(np.clip(sy - y0, 64, slab_H - 65))
        loc_x = int(np.clip(sx - x0, 64, slab_W - 65))
        if wrap_shift != 0.0:
            nx0 = (float(nx_l2[loc_z // 4, loc_y // 4, loc_x // 4]) - 127.5) / 127.5
            ny0 = (float(ny_l2[loc_z // 4, loc_y // 4, loc_x // 4]) - 127.5) / 127.5
            nrm0 = max(1e-3, float(np.hypot(nx0, ny0)))
            loc_y = int(np.clip(round(loc_y + wrap_shift * (ny0 / nrm0)), 64, slab_H - 65))
            loc_x = int(np.clip(round(loc_x + wrap_shift * (nx0 / nrm0)), 64, slab_W - 65))

        surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
            cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=(loc_z, loc_y, loc_x), u_len=u_len, v_len=v_len
        )
        preds = eval_champion_v3_on_sheet(
            ct_slab, surf_zyx, surf_nrm, tgt.pixel_size_um, m_d3, m_d2, m_h3, m_p3b, sm, device=device, amp_dtype=amp_dtype
        )
        metrics, best_map, opp_map, pol_clean, flat_ds, best_name = score_v7_polarity_clean(ct_sheet, surf_zyx, preds)

        sv17 = _extract_17_layer_surface_volume(ct_slab, surf_zyx, surf_nrm)
        np.savez_compressed(
            out_dir / f"SV17_{lbl}.npz",
            sv17_u8=sv17,
            best_prob=best_map,
            opp_prob=opp_map,
            polarity_map=pol_clean,
            flat_mask=flat_ds,
            seed_zyx=np.array([z0 + loc_z, y0 + loc_y, x0 + loc_x]),
        )

        rec = {
            "label": lbl,
            "scroll": scroll,
            "seed_zyx": [z0 + loc_z, y0 + loc_y, x0 + loc_x],
            "best_face": best_name,
            "metrics": metrics,
            "elapsed_s": round(time.time() - ts, 1),
        }
        records.append(rec)
        print(
            f"  [{lbl:26s}] pol_score={metrics['polarity_score']:5.1f} | pol_p995={metrics['pol_p995']:.3f} | "
            f"flat={metrics['flat_frac']:.2f} pap={metrics['papyrus_frac']:.2f} | "
            f"faces=({metrics['p995_neg3']:.3f}/{metrics['p995_mid0']:.3f}/{metrics['p995_pos3']:.3f}) | "
            f"med={metrics['margin_median']:.3f} | pol_CC={metrics['pol_letter_cc']:2d} | {rec['elapsed_s']}s"
        )

        # 4-panel forensic proof figure with Strict Flat-Interior Polarity Contrast!
        fig, axes = plt.subplots(2, 2, figsize=(18, 13.5), dpi=150)
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=55, vmax=200)
        axes[0, 0].set_title(f"{lbl} — Mega-Wide CT (~{u_len*tgt.pixel_size_um/1000:.1f} x {v_len*tgt.pixel_size_um/1000:.1f} mm) | flat={metrics['flat_frac']:.0%}", fontsize=11)
        axes[0, 1].imshow(best_map, cmap="magma", vmin=0.0, vmax=0.85)
        axes[0, 1].set_title(f"Plinius-3D-v3 Champion ({best_name}) | flat p995={metrics['best_p995']:.3f} | med={metrics['margin_median']:.3f}", fontsize=11)
        axes[1, 0].imshow(pol_clean, cmap="inferno", vmin=0.0, vmax=0.55)
        axes[1, 0].set_title(f"Strict Flat-Interior Recto Polarity (best - opp) | pol_p995={metrics['pol_p995']:.3f} | pol_CC={metrics['pol_letter_cc']}", fontsize=11)
        axes[1, 1].imshow(ct_sheet[::2, ::2], cmap="gray", vmin=55, vmax=200)
        overlay_mask = (~flat_ds) | (best_map < 0.28) | (pol_clean < 0.08)
        axes[1, 1].imshow(np.ma.masked_where(overlay_mask, best_map), cmap="inferno", vmin=0.28, vmax=0.88, alpha=0.85)
        axes[1, 1].set_title(f"Polarity-Gated Clean Overlay (flat & p>=0.28 & pol>=0.08) | Score={metrics['polarity_score']:.1f}", fontsize=11)
        for ax in axes.ravel():
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"MEGAWIDE_V7_{int(round(max(0.0, metrics['polarity_score']))):03d}_{lbl}.png", bbox_inches="tight")
        plt.close(fig)

    records.sort(key=lambda r: r["metrics"]["polarity_score"], reverse=True)
    out_json = out_dir / "MEGAWIDE_V7_POLARITY_SUMMARY.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "ranked": records}, indent=2), encoding="utf-8")
    print(f"\nSaved Mega-Wide v7 Polarity Summary: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
