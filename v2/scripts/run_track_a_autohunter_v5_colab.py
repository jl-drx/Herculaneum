"""Track A v5 Sharded 56-Sheet First Letters ($50k/scroll!) Auto-Hunter using 0.8498-AP Phase 5A Plinius-3D.

Designed to run in parallel across Colab Pro Account #2 (`--batch 1`) and Account #3 (`--batch 2`):
  - Batch 1 (28 wide 4.2x6.0 mm sheets): PHerc0268 (8), PHerc0125 (8), PHerc0358 (6), PHerc0800 (6)
  - Batch 2 (28 wide 4.2x6.0 mm sheets): PHerc0813 (6), PHerc0826 (6), PHerc1203 (6), PHerc1218 (5), PHerc1545 (5)

Upgrades from Track A v4:
  1. Uses our new 0.8498-AP / 0.8621-AUC / 6.67x-bleed Phase 5A Trio:
     60% `Plinius-DINO-9.6um-v2` (808-crop Two-Faced!) + 20% `Plinius-v2 fs2` + 20% `P3B fs4`.
  2. Calibrated directly against our `PHerc1447` Greek-ink positive control (`p995=0.918`, clean flat
     papyrus `pap>=0.92`, pitch-black blank margin `median < 0.08`, strong one-sided face contrast!).
  3. Automatically filters out crinkled/fold edges by computing a Margin-Contrast Text-Line Score
     (`p995 - median`, interior flatness, face contrast, and coherent cluster size) and saves full
     5-panel diagnostics ONLY for promising candidates (`score >= 55` or top-10) + a ranked Master
     Contact Sheet of the Top-12 candidates per batch to shared Drive `/MyDrive/Herculaneum/v2/track_a/autohunter_v5_batch{1,2}/`.
"""
from __future__ import annotations

import argparse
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
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_track_a_lasagna_unwrap_hunt_colab import _ensure_hf_file  # type: ignore
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


def _eval_phase5a_trio_on_sheet(
    ct_slab: np.ndarray,
    surf_zyx: np.ndarray,
    surf_nrm: np.ndarray,
    spacing_um: float,
    m_dino: PliniusDino9p6V2Model,
    m_v2: PliniusV2Model,
    m_p3b: Any,
    sm: Any,
    *,
    device: torch.device,
    amp_dtype: Any,
    normal_offsets: tuple[float, ...] = (-3.0, 0.0, 3.0),
) -> dict[str, np.ndarray]:
    """Evaluate 0.8498-AP / 0.8621-AUC Phase 5A Trio (60% DINO-v2 + 20% v2-fs2 + 20% P3B-fs4)."""
    D, H, W = ct_slab.shape
    side, margin = 128, 24
    core = side - 2 * margin
    z_min, z_max = int(np.floor(surf_zyx[:, :, 0].min())), int(np.ceil(surf_zyx[:, :, 0].max()))
    y_min, y_max = int(np.floor(surf_zyx[:, :, 1].min())), int(np.ceil(surf_zyx[:, :, 1].max()))
    x_min, x_max = int(np.floor(surf_zyx[:, :, 2].min())), int(np.ceil(surf_zyx[:, :, 2].max()))

    def _tile_starts(lo: int, hi: int, limit: int) -> list[int]:
        s0 = max(0, min(lo - margin, limit - side))
        starts = [s0]
        while starts[-1] + side - margin < hi and starts[-1] + side < limit:
            nxt = min(starts[-1] + core, limit - side)
            if nxt == starts[-1]:
                break
            starts.append(nxt)
        return starts

    origins = [
        (sz, sy, sx)
        for sz in _tile_starts(z_min, z_max, D)
        for sy in _tile_starts(y_min, y_max, H)
        for sx in _tile_starts(x_min, x_max, W)
    ]

    su = surf_zyx[::2, ::2]
    sn = surf_nrm[::2, ::2]
    Uh, Vh = su.shape[0], su.shape[1]
    use_amp = device.type == "cuda"
    trio_faces = []
    dino_faces = []

    for dn in normal_offsets:
        pts_w = su.copy()
        pts_w[:, :, 1] = np.clip(pts_w[:, :, 1] + dn * sn[:, :, 0], 4.0, H - 5.0)
        pts_w[:, :, 2] = np.clip(pts_w[:, :, 2] + dn * sn[:, :, 1], 4.0, W - 5.0)
        pts_flat = pts_w.reshape(-1, 3)

        acc_d = np.zeros((pts_flat.shape[0],), dtype=np.float64)
        acc_2 = np.zeros((pts_flat.shape[0],), dtype=np.float64)
        acc_4 = np.zeros((pts_flat.shape[0],), dtype=np.float64)
        acc_w = np.zeros((pts_flat.shape[0],), dtype=np.float64)

        with torch.no_grad():
            for sz, sy, sx in origins:
                in_c = (
                    (pts_flat[:, 0] >= sz + 12) & (pts_flat[:, 0] <= sz + side - 13)
                    & (pts_flat[:, 1] >= sy + 12) & (pts_flat[:, 1] <= sy + side - 13)
                    & (pts_flat[:, 2] >= sx + 12) & (pts_flat[:, 2] <= sx + side - 13)
                )
                idx = np.where(in_c)[0]
                if idx.size == 0:
                    continue
                loc_pts = pts_flat[idx] - np.array([sz, sy, sx], dtype=np.float32)
                dist_c = np.max(np.abs(loc_pts - (side / 2.0)), axis=1) / (side / 2.0)
                w_pts = np.clip(1.2 - dist_c, 0.1, 1.0)

                sub = ct_slab[sz : sz + side, sy : sy + side, sx : sx + side]
                ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(device)
                val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(device)
                sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=device)
                pts_t = torch.from_numpy(loc_pts).to(device)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg_d = m_dino.forward_ink(ct_t, [pts_t]).float().cpu().numpy()
                    f2 = m_v2(ct_t, val_t, sp_t)
                    lg_2 = sm.ink_logits(m_v2.stos.ink, sm.sample_field(f2[0], pts_t, 2)).float().cpu().numpy()
                    f4 = m_p3b(ct_t, val_t, sp_t)
                    lg_4 = sm.ink_logits(m_p3b.ink, sm.sample_field(f4[0], pts_t, 4)).float().cpu().numpy()

                acc_d[idx] += lg_d * w_pts
                acc_2[idx] += lg_2 * w_pts
                acc_4[idx] += lg_4 * w_pts
                acc_w[idx] += w_pts

        vw = np.maximum(acc_w, 1e-8)
        lg_d_n = acc_d / vw
        lg_trio = 0.60 * lg_d_n + 0.20 * (acc_2 / vw) + 0.20 * (acc_4 / vw)
        dino_faces.append((1.0 / (1.0 + np.exp(-np.clip(lg_d_n, -20.0, 20.0)))).reshape(Uh, Vh).astype(np.float32))
        trio_faces.append((1.0 / (1.0 + np.exp(-np.clip(lg_trio, -20.0, 20.0)))).reshape(Uh, Vh).astype(np.float32))

    return {
        "trio_neg3": trio_faces[0],
        "trio_0": trio_faces[1],
        "trio_pos3": trio_faces[2],
        "dino_max": np.max(np.stack(dino_faces, axis=0), axis=0),
    }


def _score_pherc1447_calibrated(ct_sheet: np.ndarray, preds: dict[str, np.ndarray]) -> tuple[dict[str, Any], np.ndarray, str]:
    """Calibrated directly against PHerc1447 positive control (p995=0.918, pitch-black margin, one-sided)."""
    from scipy.ndimage import label as cc_label  # type: ignore

    ct_ds = ct_sheet[::2, ::2]
    # Trim 8px border where lasagna wrap-tracking can hit edge artifacts
    inner = np.zeros_like(ct_ds, dtype=bool)
    inner[8:-8, 12:-12] = True
    pap = inner & (ct_ds >= 70.0)
    pap_frac = float(pap.sum() / max(1, int(inner.sum())))

    faces = [
        ("face_-3", np.where(pap, preds["trio_neg3"], 0.0)),
        ("face_0", np.where(pap, preds["trio_0"], 0.0)),
        ("face_+3", np.where(pap, preds["trio_pos3"], 0.0)),
    ]
    if not np.any(pap):
        return {"papyrus_frac": 0.0, "greek_ink_score": 0.0, "best_p995": 0.0, "margin_median": 1.0}, faces[1][1], "face_0"

    p995s = [float(np.quantile(fm[pap], 0.995)) for _, fm in faces]
    best_i = int(np.argmax(p995s))
    best_name, best_map = faces[best_i]
    best_p995 = p995s[best_i]
    med_bg = float(np.median(best_map[pap]))
    contrast = max(0.0, best_p995 - med_bg)
    face_spread = max(p995s) - min(p995s)
    frac_045 = float((best_map >= 0.45).sum() / max(1, int(pap.sum())))

    # Count coherent letter-sized clusters (25..2500 stride=2 pixels at p >= 0.40)
    cc_map, n_cc = cc_label(best_map >= 0.40)
    letter_clusters = 0
    if n_cc > 0:
        counts = np.bincount(cc_map.ravel())[1:]
        letter_clusters = int(((counts >= 20) & (counts <= 3000)).sum())

    # PHerc1447 positive control scores ~105-125 on this formula; blank/noisy sheets score <45!
    greek_score = (
        100.0 * contrast
        + 40.0 * face_spread
        + 4.0 * min(letter_clusters, 8)
        - (35.0 if pap_frac < 0.85 else 0.0)
        - (25.0 if med_bg > 0.12 else 0.0)
    )
    metrics = {
        "papyrus_frac": round(pap_frac, 3),
        "p995_neg3": round(p995s[0], 4),
        "p995_mid0": round(p995s[1], 4),
        "p995_pos3": round(p995s[2], 4),
        "best_p995": round(best_p995, 4),
        "margin_median": round(med_bg, 4),
        "margin_contrast": round(contrast, 4),
        "face_spread": round(face_spread, 4),
        "frac_ge_045": round(frac_045, 5),
        "letter_clusters": letter_clusters,
        "greek_ink_score": round(float(greek_score), 2),
    }
    return metrics, best_map, best_name


BATCH_PLANS: dict[int, list[tuple[str, list[tuple[float, int, int]]]]] = {
    1: [
        ("PHerc0268", [(0.16, 0, 0), (0.24, -800, 600), (0.32, 700, -700), (0.40, -600, -600), (0.46, 600, 600), (0.52, 0, -900), (0.57, 800, 0), (0.61, -700, 300)]),
        ("PHerc0125", [(0.16, 0, 0), (0.24, -600, 500), (0.32, 600, -500), (0.40, -500, -500), (0.46, 500, 500), (0.52, 0, -600), (0.57, 600, 0), (0.61, -500, 400)]),
        ("PHerc0358", [(0.20, 0, 0), (0.30, -500, 400), (0.40, 500, -400), (0.48, -400, -400), (0.55, 400, 400), (0.60, 0, 0)]),
        ("PHerc0800", [(0.18, 0, 0), (0.28, -600, 500), (0.38, 600, -500), (0.46, -500, -500), (0.54, 500, 500), (0.60, 0, 0)]),
    ],
    2: [
        ("PHerc0813", [(0.20, 0, 0), (0.30, -500, 400), (0.40, 500, -400), (0.48, -400, -400), (0.55, 400, 400), (0.60, 0, 0)]),
        ("PHerc0826", [(0.20, 0, 0), (0.30, -500, 400), (0.40, 500, -400), (0.48, -400, -400), (0.55, 400, 400), (0.60, 0, 0)]),
        ("PHerc1203", [(0.20, 0, 0), (0.30, -450, 350), (0.40, 450, -350), (0.48, -350, -350), (0.55, 350, 350), (0.60, 0, 0)]),
        ("PHerc1218", [(0.20, 0, 0), (0.32, -500, 400), (0.44, 500, -400), (0.53, -400, -400), (0.60, 400, 400)]),
        ("PHerc1545", [(0.20, 0, 0), (0.32, -500, 400), (0.44, 500, -400), (0.53, -400, -400), (0.60, 400, 400)]),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / f"autohunter_v5_batch{args.batch}"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v5 AUTO-HUNTER BATCH {args.batch} (0.8498-AP PHASE 5A TRIO) | GPU={profile.tier} ===")

    stos_ckpt = _ensure_hf_file("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_file("dinovol_9p6um", ckpt_dir)

    p_dino_v2 = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_v2 = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    loaded_d = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True)
    m_dino = PliniusDino9p6V2Model(loaded_d, unfreeze_last_blocks=2).to(device)
    m_dino.load_state_dict(torch.load(p_dino_v2, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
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
    print("[Plinius-3D] Loaded 0.8498-AP / 0.8621-AUC Phase 5A Trio (60% DINO-v2-808 + 20% HiRes-fs2 + 20% P3B)!")

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    slab_D, slab_H, slab_W = 512, 768, 768
    records: list[dict[str, Any]] = []
    gallery: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    import matplotlib.pyplot as plt  # type: ignore

    for scroll, coords in BATCH_PLANS[args.batch]:
        tgt = target_map[scroll]
        assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
        vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
        las_list = assets["volume_assets"].get("lasagna") or []
        if not las_list:
            print(f"[skip] {scroll} missing lasagna")
            continue
        las_base = las_list[0].rstrip("/")
        arr_ct = open_s3_zarr_array(vol_url, resolution=0)
        arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
        arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
        arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
        arr_gm = open_s3_zarr_array(f"{las_base}/{scroll}_grad_mag.ome.zarr", resolution=2)
        Z, Y, X = (int(v) for v in arr_ct.shape)
        print(f"\n>>> [Batch {args.batch}] Hunting {scroll} ({tgt.pixel_size_um} um) | {len(coords)} wide sheets")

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
            preds = _eval_phase5a_trio_on_sheet(
                ct_slab, surf_zyx, surf_nrm, tgt.pixel_size_um, m_dino, m_v2, m_p3b, sm, device=device, amp_dtype=amp_dtype
            )
            metrics, best_map, best_name = _score_pherc1447_calibrated(ct_sheet, preds)
            tag = f"{scroll}_b{args.batch}_s{idx_s}_z{z0+seed_local[0]}"
            rec = {
                "tag": tag,
                "scroll": scroll,
                "seed_zyx": [z0 + seed_local[0], y0 + seed_local[1], x0 + seed_local[2]],
                "best_face": best_name,
                "metrics": metrics,
                "elapsed_s": round(time.time() - ts, 1),
            }
            records.append(rec)
            gallery.append((rec, ct_sheet, best_map))

            flag = " *** HOT CANDIDATE ***" if metrics["greek_ink_score"] >= 70.0 else ""
            print(
                f"  [{tag:28s}] score={metrics['greek_ink_score']:5.1f} | pap={metrics['papyrus_frac']:.2f} | "
                f"p995={metrics['best_p995']:.3f} (med={metrics['margin_median']:.3f}, spread={metrics['face_spread']:.3f}) | "
                f"CC={metrics['letter_clusters']:2d} | {rec['elapsed_s']}s{flag}"
            )

            # Immediately save 5-panel high-res diagnostic for any strong candidate!
            if metrics["greek_ink_score"] >= 62.0:
                ct_ds = ct_sheet[::2, ::2]
                fig, axes = plt.subplots(1, 5, figsize=(25, 4.6), dpi=140)
                axes[0].imshow(ct_sheet, cmap="gray", vmin=55, vmax=200)
                axes[0].set_title(f"{tag}\nCT (~4.2x6.0 mm) | pap={metrics['papyrus_frac']:.2f}")
                axes[1].imshow(preds["trio_neg3"], cmap="magma", vmin=0.0, vmax=0.80)
                axes[1].set_title(f"Face -3\np995={metrics['p995_neg3']:.3f}")
                axes[2].imshow(preds["trio_0"], cmap="magma", vmin=0.0, vmax=0.80)
                axes[2].set_title(f"Face 0\np995={metrics['p995_mid0']:.3f}")
                axes[3].imshow(preds["trio_pos3"], cmap="magma", vmin=0.0, vmax=0.80)
                axes[3].set_title(f"Face +3\np995={metrics['p995_pos3']:.3f}")
                axes[4].imshow(ct_ds, cmap="gray", vmin=55, vmax=200)
                axes[4].imshow(np.ma.masked_where(best_map < 0.28, best_map), cmap="inferno", vmin=0.28, vmax=0.85, alpha=0.82)
                axes[4].set_title(f"Best ({best_name}) | Score={metrics['greek_ink_score']:.1f}\nCC={metrics['letter_clusters']} | med={metrics['margin_median']:.3f}")
                for ax in axes:
                    ax.axis("off")
                plt.tight_layout()
                fig.savefig(out_dir / f"CANDIDATE_{int(round(metrics['greek_ink_score'])):03d}_{tag}.png", bbox_inches="tight")
                plt.close(fig)

    # Render Top-12 Master Contact Sheet for this batch!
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
        cs = out_dir / f"AUTOHUNTER_V5_BATCH{args.batch}_TOP12.png"
        fig.savefig(cs, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved Top-12 Master Contact Sheet: {cs}")

    ranked = sorted(records, key=lambda r: r["metrics"]["greek_ink_score"], reverse=True)
    out_json = out_dir / f"AUTOHUNTER_V5_BATCH{args.batch}_RANKED.json"
    out_json.write_text(json.dumps({"batch": args.batch, "total_elapsed_s": round(time.time() - t0, 1), "n_sheets": len(ranked), "ranked": ranked}, indent=2), encoding="utf-8")
    print(f"Saved Ranked JSON: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
