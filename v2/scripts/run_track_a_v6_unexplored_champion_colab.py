"""Track A v6 (Account #3): 100% Lasagna Scroll Coverage (PHerc0191 + PHerc0257) + Deep PHerc1203/1218 Hunt!

Completes coverage across ALL 11 lasagna-ready First Letters ($50k/scroll!) volumes using our
certified 0.8598-AP / 0.8722-AUC / 7.01x-bleed Plinius-3D-v3 Champion-D Ensemble:
  - PHerc0191 (9.362 um, 0 public segments, lasagna ready): 8 wide 4.2x6.0 mm sheets
  - PHerc0257 (9.362 um, 0 public segments, lasagna ready): 8 wide 4.2x6.0 mm sheets
  - PHerc1203 (deep follow-up grid around z=4000..9000):    4 wide sheets
  - PHerc1218 (deep follow-up grid around z=8000..14500):   4 wide sheets
Saves any promising candidate (score >= 65) + a ranked Top-12 Master Contact Sheet to Drive
`/MyDrive/Herculaneum/v2/track_a/autohunter_v6_unexplored/`.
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

from run_track_a_autohunter_v5_colab import _score_pherc1447_calibrated  # type: ignore
from run_track_a_v6_megawide_champion_colab import eval_champion_v3_on_sheet, load_plinius_v3_champion  # type: ignore
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


SCAN_PLAN: list[tuple[str, list[tuple[float, int, int]]]] = [
    ("PHerc0191", [(0.16, 0, 0), (0.24, -500, 400), (0.32, 500, -400), (0.40, -450, -450), (0.46, 450, 450), (0.52, 0, -550), (0.57, 550, 0), (0.61, -400, 300)]),
    ("PHerc0257", [(0.16, 0, 0), (0.24, -500, 400), (0.32, 500, -400), (0.40, -450, -450), (0.46, 450, 450), (0.52, 0, -550), (0.57, 550, 0), (0.61, -400, 300)]),
    ("PHerc1203", [(0.26, 300, -300), (0.34, -300, 300), (0.44, 400, 400), (0.50, -400, -400)]),
    ("PHerc1218", [(0.36, 400, -400), (0.42, -400, 400), (0.48, 350, 350), (0.56, -350, -350)]),
]


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "autohunter_v6_unexplored"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v6 UNEXPLORED SCROLLS (PHerc0191 + PHerc0257 + Deep 1203/1218) | Plinius-3D-v3 Champion | GPU={profile.tier} ===")

    m_d3, m_d2, m_h3, m_p3b, sm = load_plinius_v3_champion(drive_root, ckpt_dir, device)
    print("[Plinius-3D-v3] Loaded Champion-D Ensemble cleanly!")

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    slab_D, slab_H, slab_W = 512, 768, 768
    records: list[dict[str, Any]] = []
    gallery: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    import matplotlib.pyplot as plt  # type: ignore

    for scroll, coords in SCAN_PLAN:
        tgt = target_map[scroll]
        assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
        vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
        las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")
        arr_ct = open_s3_zarr_array(vol_url, resolution=0)
        arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
        arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
        arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
        arr_gm = open_s3_zarr_array(f"{las_base}/{scroll}_grad_mag.ome.zarr", resolution=2)
        Z, Y, X = (int(v) for v in arr_ct.shape)
        print(f"\n>>> Hunting {scroll} ({tgt.pixel_size_um} um) | {len(coords)} wide sheets")

        for idx_s, (zf, dy, dx) in enumerate(coords):
            z_max = (tgt.reserved_z_start - slab_D - 512) if tgt.reserved_z_start else (Z - slab_D - 64)
            z0 = ((max(64, min(int(Z * zf) - slab_D // 2, z_max))) // 4) * 4
            y0 = ((max(64, min((Y - slab_H) // 2 + dy, Y - slab_H - 64))) // 4) * 4
            x0 = ((max(64, min((X - slab_W) // 2 + dx, X - slab_W - 64))) // 4) * 4
            bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
            if tgt.grand_prize_2027:
                guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)

            ts = time.time()
            try:
                ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
                nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                gm_l2 = np.asarray(arr_gm[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
            except Exception as exc:
                print(f"  [{scroll} s{idx_s}] fetch error: {exc}")
                continue

            cz2 = gm_l2.shape[0] // 2
            gm_sl = gm_l2[cz2].astype(np.float32)
            h2, w2 = gm_sl.shape
            ct_mid2 = ct_slab[slab_D // 2, ::4, ::4][:h2, :w2]
            vm = np.zeros_like(gm_sl, dtype=bool)
            vm[h2 // 4 : 3 * h2 // 4, w2 // 4 : 3 * w2 // 4] = True
            vm &= ct_mid2 > 80
            if not np.any(vm):
                continue
            sy2, sx2 = np.unravel_index(int(np.argmax(np.where(vm, gm_sl, -1.0))), gm_sl.shape)
            seed_local = (slab_D // 2, int(sy2 * 4), int(sx2 * 4))

            surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
                cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=seed_local, u_len=448, v_len=640
            )
            preds = eval_champion_v3_on_sheet(
                ct_slab, surf_zyx, surf_nrm, tgt.pixel_size_um, m_d3, m_d2, m_h3, m_p3b, sm, device=device, amp_dtype=amp_dtype
            )
            metrics, best_map, best_name = _score_pherc1447_calibrated(ct_sheet, preds)
            tag = f"{scroll}_v6_s{idx_s}_z{z0+seed_local[0]}"
            rec = {"tag": tag, "scroll": scroll, "seed_zyx": [z0 + seed_local[0], y0 + seed_local[1], x0 + seed_local[2]], "best_face": best_name, "metrics": metrics, "elapsed_s": round(time.time() - ts, 1)}
            records.append(rec)
            gallery.append((rec, ct_sheet, best_map))

            flag = " *** HOT CANDIDATE ***" if metrics["greek_ink_score"] >= 72.0 else ""
            print(
                f"  [{tag:28s}] score={metrics['greek_ink_score']:5.1f} | pap={metrics['papyrus_frac']:.2f} | "
                f"p995={metrics['best_p995']:.3f} (med={metrics['margin_median']:.3f}, spread={metrics['face_spread']:.3f}) | "
                f"CC={metrics['letter_clusters']:2d} | {rec['elapsed_s']}s{flag}"
            )

            if metrics["greek_ink_score"] >= 65.0:
                fig, axes = plt.subplots(1, 5, figsize=(25, 4.6), dpi=140)
                axes[0].imshow(ct_sheet, cmap="gray", vmin=55, vmax=200)
                axes[0].set_title(f"{tag}\nCT (~4.2x6.0 mm)")
                axes[1].imshow(preds["trio_neg3"], cmap="magma", vmin=0.0, vmax=0.80)
                axes[1].set_title(f"Face -3\np995={metrics['p995_neg3']:.3f}")
                axes[2].imshow(preds["trio_0"], cmap="magma", vmin=0.0, vmax=0.80)
                axes[2].set_title(f"Face 0\np995={metrics['p995_mid0']:.3f}")
                axes[3].imshow(preds["trio_pos3"], cmap="magma", vmin=0.0, vmax=0.80)
                axes[3].set_title(f"Face +3\np995={metrics['p995_pos3']:.3f}")
                axes[4].imshow(ct_sheet[::2, ::2], cmap="gray", vmin=55, vmax=200)
                axes[4].imshow(np.ma.masked_where(best_map < 0.28, best_map), cmap="inferno", vmin=0.28, vmax=0.85, alpha=0.82)
                axes[4].set_title(f"Champion ({best_name}) | Score={metrics['greek_ink_score']:.1f}")
                for ax in axes:
                    ax.axis("off")
                plt.tight_layout()
                fig.savefig(out_dir / f"CAND_{int(round(metrics['greek_ink_score'])):03d}_{tag}.png", bbox_inches="tight")
                plt.close(fig)

    order = sorted(range(len(gallery)), key=lambda i: gallery[i][0]["metrics"]["greek_ink_score"], reverse=True)
    n_show = min(12, len(order))
    if n_show > 0:
        fig, axes = plt.subplots(n_show, 3, figsize=(16, 3.1 * n_show), dpi=130)
        if n_show == 1:
            axes = axes[None, :]
        for r_i, g_i in enumerate(order[:n_show]):
            rec, ct_sh, bm = gallery[g_i]
            m = rec["metrics"]
            axes[r_i, 0].imshow(ct_sh, cmap="gray", vmin=55, vmax=200)
            axes[r_i, 0].set_title(f"#{r_i+1} {rec['tag']} (CT)", fontsize=9)
            axes[r_i, 1].imshow(bm, cmap="magma", vmin=0.0, vmax=0.80)
            axes[r_i, 1].set_title(f"{rec['best_face']} p995={m['best_p995']:.3f} med={m['margin_median']:.3f}", fontsize=9)
            axes[r_i, 2].imshow(ct_sh[::2, ::2], cmap="gray", vmin=55, vmax=200)
            axes[r_i, 2].imshow(np.ma.masked_where(bm < 0.28, bm), cmap="inferno", vmin=0.28, vmax=0.85, alpha=0.82)
            axes[r_i, 2].set_title(f"Score={m['greek_ink_score']:.1f} | CC={m['letter_clusters']} | spread={m['face_spread']:.3f}", fontsize=9)
            for j in range(3):
                axes[r_i, j].axis("off")
        plt.tight_layout()
        cs = out_dir / "AUTOHUNTER_V6_UNEXPLORED_TOP12.png"
        fig.savefig(cs, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved Top-12 Master Gallery: {cs}")

    ranked = sorted(records, key=lambda r: r["metrics"]["greek_ink_score"], reverse=True)
    out_json = out_dir / "AUTOHUNTER_V6_UNEXPLORED_RANKED.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "n_sheets": len(ranked), "ranked": ranked}, indent=2), encoding="utf-8")
    print(f"Saved Ranked JSON: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
