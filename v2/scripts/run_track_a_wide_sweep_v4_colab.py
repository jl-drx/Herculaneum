"""Track A v4: Glass-Smooth Wide Unwrap Sweep across 3 Untouched First Letters Scrolls + PHerc1447 Positive Control.

Runs on Account #2 (T4-16GB) in parallel with Track B Phase 5A on Account #1 (L4-24GB).
1. Positive-Control Calibration on PHerc1447 (8.64 um, 116 keV, strictly below Gate 1 reserved_z_start=16198):
   Reads a verified public `PHerc1447` segment's `meta.json` bbox from S3 (lower 2/3 Z) and runs our
   exact glass-smooth 2D lasagna unwrapper + 0.8465-AP Plinius-3D Cross-Arch Trio so we visually
   calibrate the exact appearance of known Greek ink on an 8.64 um scroll!
2. Broad Multi-Scroll First Letters ($50k/scroll) Hunt on 3 completely unsegmented scrolls:
   - PHerc0358 (9.362 um, 113 keV, 0 public segments, lasagna ready) — 2 wide 4.2x6.0 mm sheets
   - PHerc0813 (9.362 um, 113 keV, 0 public segments, lasagna ready) — 2 wide 4.2x6.0 mm sheets
   - PHerc0826 (9.362 um, 113 keV, 0 public segments, lasagna ready) — 2 wide 4.2x6.0 mm sheets
   All strictly Gate-1 audited below `reserved_z_start`.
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

from herculaneum_v2.catalog import TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import fetch_s3_bytes_safe, select_gpu_profile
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
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


def _find_pherc1447_posctrl_seeds(assets: dict[str, Any], max_z_safe: int) -> list[tuple[str, tuple[int, int, int]]]:
    """Find up to 2 verified public PHerc1447 segment centers strictly below max_z_safe."""
    seeds: list[tuple[str, tuple[int, int, int]]] = []
    for seg in assets.get("segments", []):
        tif_urls = seg["assets"].get("tifxyz") or seg["assets"].get("tifxyz-normalized") or []
        if not tif_urls:
            continue
        meta_url = tif_urls[0].rstrip("/") + "/meta.json"
        try:
            meta = json.loads(fetch_s3_bytes_safe(meta_url).decode("utf-8"))
            bbox = meta.get("bbox")
            if not bbox or len(bbox) != 2:
                continue
            # tifxyz meta.json bbox is [[x0, y0, z0], [x1, y1, z1]]
            (x0, y0, z0), (x1, y1, z1) = bbox
            zc = int(round(0.5 * (z0 + z1)))
            yc = int(round(0.5 * (y0 + y1)))
            xc = int(round(0.5 * (x0 + x1)))
            if zc < max_z_safe - 512 and zc > 512:
                seeds.append((f"POSCTRL_PHerc1447_{seg['segment_id']}", (zc, yc, xc)))
                if len(seeds) >= 2:
                    break
        except Exception:
            continue
    return seeds


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "plinius_wide_sweep_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v4: PHerc1447 POS-CTRL + 3 UNTOUCHED FIRST LETTERS SCROLLS | GPU={profile.tier} ===")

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

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    slab_D, slab_H, slab_W = 512, 768, 768
    records: list[dict[str, Any]] = []
    import matplotlib.pyplot as plt  # type: ignore

    # Build scroll job list: PHerc1447 positive controls + 3 untouched scrolls (PHerc0358, PHerc0813, PHerc0826)
    scroll_jobs: list[tuple[str, list[tuple[str, tuple[int, int, int] | None, float]]]] = []

    a1447 = fetch_live_scroll_assets("PHerc1447", target_map["PHerc1447"].volume_id)
    pos_seeds = _find_pherc1447_posctrl_seeds(a1447, max_z_safe=target_map["PHerc1447"].reserved_z_start or 16198)
    print(f"[PHerc1447] Found {len(pos_seeds)} Gate-1-safe positive control seeds:", pos_seeds)
    if pos_seeds:
        scroll_jobs.append(("PHerc1447", [(tag, zyx, 0.0) for tag, zyx in pos_seeds]))

    for sc in ("PHerc0358", "PHerc0813", "PHerc0826"):
        scroll_jobs.append((sc, [(f"{sc}_s0_z35pct", None, 0.35), (f"{sc}_s1_z52pct", None, 0.52)]))

    for scroll, items in scroll_jobs:
        tgt = target_map[scroll]
        assets = a1447 if scroll == "PHerc1447" else fetch_live_scroll_assets(scroll, tgt.volume_id)
        vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
        las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")
        arr_ct = open_s3_zarr_array(vol_url, resolution=0)
        arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
        arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
        arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
        arr_gm = open_s3_zarr_array(f"{las_base}/{scroll}_grad_mag.ome.zarr", resolution=2)
        Z, Y, X = (int(v) for v in arr_ct.shape)
        print(f"\n>>> {scroll} ({tgt.pixel_size_um} um, {tgt.energy_keV} keV) | shape={arr_ct.shape}")

        for tag, fixed_zyx, z_frac in items:
            if fixed_zyx is not None:
                sz, sy, sx = fixed_zyx
            else:
                sz = int(Z * z_frac)
                sy, sx = Y // 2, X // 2
            z_max = (tgt.reserved_z_start - slab_D - 512) if tgt.reserved_z_start else (Z - slab_D - 64)
            z0 = ((max(64, min(sz - slab_D // 2, z_max))) // 4) * 4
            y0 = ((max(64, min(sy - slab_H // 2, Y - slab_H - 64))) // 4) * 4
            x0 = ((max(64, min(sx - slab_W // 2, X - slab_W - 64))) // 4) * 4
            bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
            if tgt.grand_prize_2027:
                guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)

            ts = time.time()
            ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
            cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
            nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
            ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
            gm_l2 = np.asarray(arr_gm[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

            if fixed_zyx is not None:
                seed_local = (int(np.clip(sz - z0, 64, slab_D - 65)), int(np.clip(sy - y0, 64, slab_H - 65)), int(np.clip(sx - x0, 64, slab_W - 65)))
            else:
                cz2 = gm_l2.shape[0] // 2
                gm_sl = gm_l2[cz2].astype(np.float32)
                h2, w2 = gm_sl.shape
                ct_mid2 = ct_slab[slab_D // 2, ::4, ::4][:h2, :w2]
                vm = np.zeros_like(gm_sl, dtype=bool)
                vm[h2 // 4 : 3 * h2 // 4, w2 // 4 : 3 * w2 // 4] = True
                vm &= ct_mid2 > 75
                if not np.any(vm):
                    print(f"  [{tag}] skipped: no solid papyrus seed")
                    continue
                sy2, sx2 = np.unravel_index(int(np.argmax(np.where(vm, gm_sl, -1.0))), gm_sl.shape)
                seed_local = (slab_D // 2, int(sy2 * 4), int(sx2 * 4))

            surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
                cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=seed_local, u_len=448, v_len=640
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

            s_neg = float(np.quantile(p_neg[pap], 0.995)) if np.any(pap) else 0.0
            s_mid = float(np.quantile(p_mid[pap], 0.995)) if np.any(pap) else 0.0
            s_pos = float(np.quantile(p_pos[pap], 0.995)) if np.any(pap) else 0.0
            best_name, best_map = max([("face_-3", p_neg), ("face_0", p_mid), ("face_+3", p_pos)], key=lambda kv: float(np.quantile(kv[1][pap], 0.995)) if np.any(pap) else 0.0)
            frac04 = float((best_map >= 0.40).sum() / max(1, int(pap.sum())))
            dino995 = float(np.quantile(p_dino[pap], 0.995)) if np.any(pap) else 0.0

            rec = {
                "tag": tag,
                "scroll": scroll,
                "seed_zyx": [z0 + seed_local[0], y0 + seed_local[1], x0 + seed_local[2]],
                "papyrus_frac": round(float(pap.mean()), 3),
                "p995_neg3": round(s_neg, 4),
                "p995_mid0": round(s_mid, 4),
                "p995_pos3": round(s_pos, 4),
                "best_face": best_name,
                "best_face_p995": round(max(s_neg, s_mid, s_pos), 4),
                "best_face_frac_ge_04": round(frac04, 5),
                "dino_p995": round(dino995, 4),
                "elapsed_s": round(time.time() - ts, 1),
            }
            records.append(rec)
            print(
                f"  [{tag:30s}] pap={rec['papyrus_frac']:.2f} | faces=({s_neg:.3f}/{s_mid:.3f}/{s_pos:.3f}) | "
                f"best={best_name} (>=0.4={100*frac04:.2f}%) | dino={dino995:.3f} | {rec['elapsed_s']}s"
            )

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
            axes[4].imshow(np.ma.masked_where(best_map < 0.25, best_map), cmap="inferno", vmin=0.25, vmax=0.75, alpha=0.82)
            axes[4].set_title(f"Best Face ({best_name}) Overlay\n>=0.4: {100*frac04:.2f}%")
            for ax in axes:
                ax.axis("off")
            plt.tight_layout()
            fig.savefig(out_dir / f"SWEEP_{tag}.png", bbox_inches="tight")
            plt.close(fig)

    out_json = out_dir / "TRACK_A_WIDE_SWEEP_V4_SUMMARY.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "sheets": records}, indent=2), encoding="utf-8")
    print(f"Saved: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
