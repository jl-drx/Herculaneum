"""Track A v6 (Account #2): Mega-Wide Full-Column (~7.8 x 10.2 mm) Unwrapping with Plinius-3D-v3 Champion-D!

Upgrades Track A to our newly certified 0.8598-AP / 0.8722-AUC / 0.0000-FPR / 0.2674-FPR@80R / 7.01x-bleed
Plinius-3D-v3 Champion-D Ensemble (35% DINO-v3-s1 + 25% DINO-v2 + 25% HiRes-fs2-v3-s1 + 15% P3B-fs4):
  - Expands physical sheet size to 832 x 1088 voxels (~7.8 x 10.2 mm, 3.2x the area of Track A v5 —
    wide enough to show entire multi-line Greek columns!).
  - Evaluates:
      1. POSCTRL_PHerc1447 (known-ink 8.64 um mega-wide calibration strictly below Gate 1 z=16198)
      2. PHerc1203_b2_s1_z5692 (#1 First Letters lead, 98% solid, spread=0.118) + +/-18 vox adjacent wraps
      3. PHerc1218_b2_s2_z10228 (8.64 um 116 keV, 96% solid, spread=0.136)
      4. PHerc0358_b1_s1_z4420 (97% solid, med=0.065)
      5. PHerc0125_b1_s5_z10836 (98% solid, spread=0.095)
  - Saves ultra-high-res 5-panel MEGAWIDE_*.png diagnostics AND 17-slice (-8..+8 normal voxels)
    unwrapped surface stacks (.npz) to Drive `/MyDrive/Herculaneum/v2/track_a/megawide_v6_champion/`
    ready for direct reader-v4 / argus-v3 cross-verification!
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
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_track_a_autohunter_v5_colab import _score_pherc1447_calibrated  # type: ignore
from run_track_a_lasagna_unwrap_hunt_colab import _ensure_hf_file  # type: ignore
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


def load_plinius_v3_champion(drive_root: Path, ckpt_dir: Path, device: torch.device) -> tuple[Any, Any, Any, Any, Any]:
    """Load the certified 0.8598-AP / 0.8722-AUC / 7.01x-bleed Plinius-3D-v3 Champion-D Ensemble."""
    stos_ckpt = _ensure_hf_file("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_file("dinovol_9p6um", ckpt_dir)

    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    p_d3 = p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt"
    p_d2 = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_h3 = p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    ld3 = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True)
    m_d3 = PliniusDino9p6V2Model(ld3, unfreeze_last_blocks=3).to(device)
    m_d3.load_state_dict(torch.load(p_d3, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    m_d3.eval()

    ld2 = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True)
    m_d2 = PliniusDino9p6V2Model(ld2, unfreeze_last_blocks=2).to(device)
    m_d2.load_state_dict(torch.load(p_d2, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    m_d2.eval()

    sm = load_stos_model_module("/content/villa")
    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_h3 = PliniusV2Model(sb, skip_channels=24).to(device)
    m_h3.load_state_dict(torch.load(p_h3, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    m_h3.eval()

    m_p3b, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_p3b.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    m_p3b.eval()
    return m_d3, m_d2, m_h3, m_p3b, sm


def eval_champion_v3_on_sheet(
    ct_slab: np.ndarray,
    surf_zyx: np.ndarray,
    surf_nrm: np.ndarray,
    spacing_um: float,
    m_d3: Any,
    m_d2: Any,
    m_h3: Any,
    m_p3b: Any,
    sm: Any,
    *,
    device: torch.device,
    amp_dtype: Any,
    normal_offsets: tuple[float, ...] = (-3.0, 0.0, 3.0),
) -> dict[str, np.ndarray]:
    """Evaluate 0.8598-AP Champion-D (35% DINO-v3-s1 + 25% DINO-v2 + 25% HiRes-v3-s1 + 15% P3B) on S(u,v)."""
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

    su, sn = surf_zyx[::2, ::2], surf_nrm[::2, ::2]
    Uh, Vh = su.shape[0], su.shape[1]
    use_amp = device.type == "cuda"
    trio_faces = []

    for dn in normal_offsets:
        pts_w = su.copy()
        pts_w[:, :, 1] = np.clip(pts_w[:, :, 1] + dn * sn[:, :, 0], 4.0, H - 5.0)
        pts_w[:, :, 2] = np.clip(pts_w[:, :, 2] + dn * sn[:, :, 1], 4.0, W - 5.0)
        pts_flat = pts_w.reshape(-1, 3)

        acc_ens = np.zeros((pts_flat.shape[0],), dtype=np.float64)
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
                    lg_d3 = m_d3.forward_ink(ct_t, [pts_t]).float().cpu().numpy()
                    lg_d2 = m_d2.forward_ink(ct_t, [pts_t]).float().cpu().numpy()
                    f2 = m_h3(ct_t, val_t, sp_t)
                    lg_h3 = sm.ink_logits(m_h3.stos.ink, sm.sample_field(f2[0], pts_t, 2)).float().cpu().numpy()
                    f4 = m_p3b(ct_t, val_t, sp_t)
                    lg_p3 = sm.ink_logits(m_p3b.ink, sm.sample_field(f4[0], pts_t, 4)).float().cpu().numpy()

                lg_c = 0.35 * lg_d3 + 0.25 * lg_d2 + 0.25 * lg_h3 + 0.15 * lg_p3
                acc_ens[idx] += lg_c * w_pts
                acc_w[idx] += w_pts

        lg_norm = acc_ens / np.maximum(acc_w, 1e-8)
        trio_faces.append((1.0 / (1.0 + np.exp(-np.clip(lg_norm, -20.0, 20.0)))).reshape(Uh, Vh).astype(np.float32))

    return {"trio_neg3": trio_faces[0], "trio_0": trio_faces[1], "trio_pos3": trio_faces[2]}


def _extract_17_layer_surface_volume(ct_slab: np.ndarray, surf_zyx: np.ndarray, surf_nrm: np.ndarray) -> np.ndarray:
    """Extract 17-slice (-8..+8 vox along sheet normal) uint8 surface volume ready for reader-v4/argus-v3!"""
    from scipy.ndimage import map_coordinates  # type: ignore

    D, H, W = ct_slab.shape
    U, V, _ = surf_zyx.shape
    sv = np.zeros((17, U, V), dtype=np.uint8)
    for k, dn in enumerate(range(-8, 9)):
        coords = np.stack(
            [
                np.clip(surf_zyx[:, :, 0], 0.0, D - 1.0),
                np.clip(surf_zyx[:, :, 1] + float(dn) * surf_nrm[:, :, 0], 0.0, H - 1.0),
                np.clip(surf_zyx[:, :, 2] + float(dn) * surf_nrm[:, :, 1], 0.0, W - 1.0),
            ],
            axis=0,
        )
        sv[k] = np.clip(np.round(map_coordinates(ct_slab.astype(np.float32), coords, order=1, mode="nearest")), 0, 255).astype(np.uint8)
    return sv


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "megawide_v6_champion"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v6 MEGA-WIDE COLUMN ZOOM-IN (Plinius-3D-v3 Champion-D 0.860 AP) | GPU={profile.tier} ===")

    m_d3, m_d2, m_h3, m_p3b, sm = load_plinius_v3_champion(drive_root, ckpt_dir, device)
    print("[Plinius-3D-v3] Loaded Champion-D (35% DINO-v3-s1 + 25% DINO-v2 + 25% HiRes-v3-s1 + 15% P3B)!")

    # Load exact world seed coordinates from Batch 1 & Batch 2 ranked JSONs (plus PHerc1447 positive control!)
    b1_json = drive_root / "track_a" / "autohunter_v5_batch1" / "AUTOHUNTER_V5_BATCH1_RANKED.json"
    b2_json = drive_root / "track_a" / "autohunter_v5_batch2" / "AUTOHUNTER_V5_BATCH2_RANKED.json"
    seed_lookup: dict[str, tuple[str, tuple[int, int, int]]] = {}
    for jp in (b1_json, b2_json):
        if jp.exists():
            for r in json.loads(jp.read_text(encoding="utf-8")).get("ranked", []):
                seed_lookup[r["tag"]] = (r["scroll"], tuple(int(x) for x in r["seed_zyx"]))

    jobs: list[tuple[str, str, tuple[int, int, int], float]] = [
        ("POSCTRL_PHerc1447_megawide", "PHerc1447", (4984, 3716, 4286), 0.0),
    ]
    for tag, shift in [
        ("PHerc1203_b2_s1_z5692", 0.0),
        ("PHerc1203_b2_s1_z5692", 18.0),
        ("PHerc1203_b2_s1_z5692", -18.0),
        ("PHerc1218_b2_s2_z10228", 0.0),
        ("PHerc0358_b1_s1_z4420", 0.0),
        ("PHerc0125_b1_s5_z10836", 0.0),
    ]:
        if tag in seed_lookup:
            sc, zyx = seed_lookup[tag]
            lbl = f"{tag}_w{int(shift):+d}" if shift != 0 else tag
            jobs.append((lbl, sc, zyx, shift))

    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    slab_D, slab_H, slab_W = 896, 1216, 1216
    u_len, v_len = 832, 1088  # ~7.8 x 10.2 mm full column width!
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
        print(f"\n>>> Mega-Wide Unwrapping {lbl} ({scroll} @ {tgt.pixel_size_um} um, seed=({sz},{sy},{sx})) ...")
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
        nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
        ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

        loc_z, loc_y, loc_x = int(np.clip(sz - z0, 64, slab_D - 65)), int(np.clip(sy - y0, 64, slab_H - 65)), int(np.clip(sx - x0, 64, slab_W - 65))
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
        metrics, best_map, best_name = _score_pherc1447_calibrated(ct_sheet, preds)

        # Save 17-slice unwrapped surface stack (.npz) for direct reader-v4/argus-v3 cross-check!
        sv17 = _extract_17_layer_surface_volume(ct_slab, surf_zyx, surf_nrm)
        np.savez_compressed(out_dir / f"SV17_{lbl}.npz", sv17_u8=sv17, best_prob=best_map, seed_zyx=np.array([z0 + loc_z, y0 + loc_y, x0 + loc_x]))

        rec = {"label": lbl, "scroll": scroll, "seed_zyx": [z0 + loc_z, y0 + loc_y, x0 + loc_x], "best_face": best_name, "metrics": metrics, "elapsed_s": round(time.time() - ts, 1)}
        records.append(rec)
        print(
            f"  [{lbl:30s}] score={metrics['greek_ink_score']:5.1f} | pap={metrics['papyrus_frac']:.2f} | "
            f"faces=({metrics['p995_neg3']:.3f}/{metrics['p995_mid0']:.3f}/{metrics['p995_pos3']:.3f}) | "
            f"med={metrics['margin_median']:.3f} | CC={metrics['letter_clusters']:2d} | {rec['elapsed_s']}s"
        )

        # Save ultra-high-res 4-panel Mega-Wide diagnostic (CT, Best Face Prob, Opposite Face Prob, Overlay!)
        opp_key = "trio_pos3" if best_name == "face_-3" else "trio_neg3"
        fig, axes = plt.subplots(2, 2, figsize=(18, 13.5), dpi=150)
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=55, vmax=200)
        axes[0, 0].set_title(f"{lbl} — Glass-Smooth Mega-Wide CT (~{u_len*tgt.pixel_size_um/1000:.1f} x {v_len*tgt.pixel_size_um/1000:.1f} mm)", fontsize=11)
        axes[0, 1].imshow(best_map, cmap="magma", vmin=0.0, vmax=0.85)
        axes[0, 1].set_title(f"Plinius-3D-v3 Champion ({best_name}) | p995={metrics['best_p995']:.3f} | med={metrics['margin_median']:.3f}", fontsize=11)
        axes[1, 0].imshow(preds[opp_key], cmap="magma", vmin=0.0, vmax=0.85)
        axes[1, 0].set_title(f"Opposite Face ({opp_key}) — Recto/Verso Polarity Check (spread={metrics['face_spread']:.3f})", fontsize=11)
        axes[1, 1].imshow(ct_sheet[::2, ::2], cmap="gray", vmin=55, vmax=200)
        axes[1, 1].imshow(np.ma.masked_where(best_map < 0.28, best_map), cmap="inferno", vmin=0.28, vmax=0.88, alpha=0.82)
        axes[1, 1].set_title(f"Champion Overlay (p>=0.28) | Score={metrics['greek_ink_score']:.1f} | CC={metrics['letter_clusters']}", fontsize=11)
        for ax in axes.ravel():
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"MEGAWIDE_{int(round(metrics['greek_ink_score'])):03d}_{lbl}.png", bbox_inches="tight")
        plt.close(fig)

    out_json = out_dir / "MEGAWIDE_V6_SUMMARY.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "sheets": records}, indent=2), encoding="utf-8")
    print(f"\nSaved Mega-Wide v6 Summary: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
