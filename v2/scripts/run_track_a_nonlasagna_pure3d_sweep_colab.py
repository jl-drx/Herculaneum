"""Track A Stealth Discovery (GPU #2, T4-16GB): Pure-3D Plinius-3D-v5 Sweep of ALL 6 Non-Lasagna First Letters Scrolls!

Targets the 6 completely UNTOUCHED non-lasagna First Letters scrolls (ZERO public segments, ZERO top-z reserve!):
  - PHerc0483B (Brand-new Nov 24, 2026 8.64 um 116 keV scan!)
  - PHerc0483A (8.64 um 116 keV)
  - PHerc0175A (8.64 um 116 keV)
  - PHerc0175B (8.64 um 116 keV)
  - PHerc0490A (8.64 um 116 keV)
  - PHerc0490B (8.64 um 116 keV)

Compute-Budgeted 2-Stage Pipeline (~16-20 min on T4 = ~0.45 CU!):
  - Stage 1 (~3 min): Fast Pure-3D `Plinius-DINO-9.6um-v3-s1` sweep across 18 clean mid-radius papyrus
    128^3 cubes per scroll (108 cubes total across all 6 scrolls!).
  - Stage 2 (~12-15 min): Full `Plinius-3D-v5` (224^3 = 1.94 mm) + Structure-Tensor Auto-Flattening
    (zero lasagna needed!) + 2D `Reader-V4` + `Argus-V3` 3-Way Verification on the #1 winning hotspot
    of EVERY scroll (6 full forensic visual reports!).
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
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt, infer_plinius_volume  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    _pick_best_dir,
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)


def _open_s3_zarr_retry(url: str, resolution: int, retries: int = 4) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return open_s3_zarr_array(url, resolution=resolution)
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed opening {url} res={resolution} after {retries} attempts: {last_exc}")


def _sample_papyrus_cubes_for_scroll(arr_ct_l2: Any, Z: int, Y: int, X: int, z_fracs: tuple[float, ...] = (0.28, 0.50, 0.72), n_per_z: int = 6) -> list[tuple[int, int, int]]:
    """Auto-locate clean mid-radius papyrus 128^3 cube origins across 3 Z heights (avoids air & bright minerals)."""
    origins: list[tuple[int, int, int]] = []
    for zf in z_fracs:
        z_l0 = int(np.clip(round(Z * zf), 256, Z - 257))
        z2 = int(np.clip(z_l0 // 4, 0, arr_ct_l2.shape[0] - 1))
        sl = np.asarray(arr_ct_l2[z2], dtype=np.uint8)
        H2, W2 = sl.shape
        pap = (sl >= 55) & (sl <= 210)
        ys, xs = np.where(pap)
        if ys.size < 500:
            continue
        cy, cx = float(ys.mean()), float(xs.mean())
        r_max = float(np.percentile(np.hypot(ys - cy, xs - cx), 95))
        for k in range(n_per_z):
            ang = (2.0 * np.pi * k) / float(n_per_z) + 0.35 * zf
            r_mult = 0.38 if (k % 2 == 0) else 0.58
            ty = int(np.clip(round(cy + r_mult * r_max * np.sin(ang)), 64, H2 - 65))
            tx = int(np.clip(round(cx + r_mult * r_max * np.cos(ang)), 64, W2 - 65))
            blk = sl[ty - 16 : ty + 16, tx - 16 : tx + 16]
            if float(((blk >= 55) & (blk <= 210)).mean()) < 0.35:
                continue
            z0 = int(np.clip(z_l0 - 64, 64, Z - 192))
            y0 = int(np.clip(ty * 4 - 64, 64, Y - 192))
            x0 = int(np.clip(tx * 4 - 64, 64, X - 192))
            origins.append((z0, y0, x0))
    return origins


def _extract_structure_tensor_tangent_patch(
    ct_slab: np.ndarray,
    prob_v5_ds2: np.ndarray,
    patch_hw: int = 384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate local papyrus normal via 3D CT gradient covariance (ZERO lasagna needed!) and sample 17-layer SV + 3D prob."""
    from scipy.ndimage import gaussian_filter, map_coordinates  # type: ignore

    D, H, W = ct_slab.shape
    # Center around the highest-signal 3D Plinius-v5 hotspot inside the interior of the slab
    p_in = prob_v5_ds2[16:-16, 24:-24, 24:-24]
    pz, py, px = np.unravel_index(int(np.argmax(p_in)), p_in.shape)
    cz, cy, cx = (pz + 16) * 2, (py + 24) * 2, (px + 24) * 2

    # Compute local 2D XY gradient covariance (scroll wraps run roughly vertically along Z!)
    sub = gaussian_filter(ct_slab[max(0, cz - 32) : min(D, cz + 32), max(0, cy - 48) : min(H, cy + 48), max(0, cx - 48) : min(W, cx + 48)].astype(np.float32), sigma=1.5)
    gy, gx = np.gradient(sub, axis=(1, 2))
    cov = np.array([[float((gy * gy).mean()), float((gy * gx).mean())], [float((gy * gx).mean()), float((gx * gx).mean())]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(cov)
    ny, nx = float(vecs[0, 1]), float(vecs[1, 1])  # Principal gradient eigenvector = sheet normal in XY!
    nrm = max(1e-6, float(np.hypot(ny, nx)))
    ny, nx = ny / nrm, nx / nrm
    ty, tx = nx, -ny  # Sheet tangent vector in XY!

    # Sample 17 layers (-8..+8 along normal) x (u_len=256 along Z) x (v_len=patch_hw along tangent)
    u_len = min(256, D - 16)
    v_len = min(patch_hw, min(H, W) - 32)
    u_ax = np.linspace(-u_len / 2.0, u_len / 2.0, u_len, dtype=np.float32)
    v_ax = np.linspace(-v_len / 2.0, v_len / 2.0, v_len, dtype=np.float32)
    uu, vv = np.meshgrid(u_ax, v_ax, indexing="ij")

    sv17 = np.empty((17, u_len, v_len), dtype=np.uint8)
    for k, off in enumerate(range(-8, 9)):
        zz = np.clip(cz + uu, 1.0, D - 2.0)
        yy = np.clip(cy + vv * ty + off * ny, 1.0, H - 2.0)
        xx = np.clip(cx + vv * tx + off * nx, 1.0, W - 2.0)
        sv17[k] = map_coordinates(ct_slab, np.stack([zz, yy, xx], axis=0), order=1, mode="nearest", output=np.uint8)

    # Sample Plinius-3D-v5 max across +/-3 vox around the local sheet plane
    p3_best = np.zeros((u_len, v_len), dtype=np.float32)
    for off in (-3.0, 0.0, 3.0):
        zz = np.clip((cz + uu) / 2.0, 0.0, prob_v5_ds2.shape[0] - 1.0)
        yy = np.clip((cy + vv * ty + off * ny) / 2.0, 0.0, prob_v5_ds2.shape[1] - 1.0)
        xx = np.clip((cx + vv * tx + off * nx) / 2.0, 0.0, prob_v5_ds2.shape[2] - 1.0)
        p_sl = map_coordinates(prob_v5_ds2, np.stack([zz, yy, xx], axis=0), order=1, mode="nearest")
        p3_best = np.maximum(p3_best, p_sl)

    return sv17, p3_best, np.array([cz, cy, cx], dtype=np.int64)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    release_dir = drive_root / "releases" / "plinius_3d_v5_submission"
    out_dir = drive_root / "track_a" / "nonlasagna_pure3d_v5"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    print(f"=== TRACK A NON-LASAGNA PURE-3D PLINIUS-v5 SWEEP (6 UNTOUCHED SCROLLS) | GPU={profile.tier} ===")

    targets = [t for t in TARGET_SCROLLS if t.first_letters_2027 and not t.has_lasagna]
    print("Targets:", [t.scroll for t in targets])

    # STAGE 1: Ultra-fast single-ViT (`Plinius-DINO-9.6um-v3-s1`) triage across 108 papyrus cubes (~3 min!)
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    m_vit = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    m_vit.load_state_dict(torch.load(release_dir / "plinius_dino_9p6um_v3_s1.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    m_vit.eval()

    q_ax = (np.arange(16, dtype=np.float32) + 0.5) * 8.0  # 16^3 fast query grid (4096 pts/cube)
    qz, qy, qx = np.meshgrid(q_ax, q_ax, q_ax, indexing="ij")
    q_pts = torch.from_numpy(np.stack([qz.ravel(), qy.ravel(), qx.ravel()], axis=1)).to(device)

    stage1_winners: list[dict[str, Any]] = []
    for tgt in targets:
        ts = time.time()
        try:
            assets = fetch_live_scroll_assets(tgt.scroll, tgt.volume_id)
            vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
            arr_ct = _open_s3_zarr_retry(vol_url, resolution=0)
            arr_ct_l2 = _open_s3_zarr_retry(vol_url, resolution=2)
            Z, Y, X = tgt.shape_zyx
            origins = _sample_papyrus_cubes_for_scroll(arr_ct_l2, Z, Y, X, z_fracs=(0.28, 0.50, 0.72), n_per_z=6)
        except Exception as exc:
            print(f"  [Stage 1 {tgt.scroll:10s}] S3 open error (skipping): {exc}")
            continue

        scored: list[dict[str, Any]] = []
        with torch.no_grad():
            for (z0, y0, x0) in origins:
                try:
                    cube = np.asarray(arr_ct[z0 : z0 + 128, y0 : y0 + 128, x0 : x0 + 128], dtype=np.uint8)
                except Exception:
                    continue
                if int(cube.max()) < 60:
                    continue
                ct_t = torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg = m_vit.forward_ink(ct_t, [q_pts]).float().cpu().numpy()
                pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
                p995, p99, med = float(np.percentile(pr, 99.5)), float(np.percentile(pr, 99.0)), float(np.median(pr))
                # Favor sharp concentrated signal above dark blank background
                score = (p995 - med) * 0.6 + (p99 - med) * 0.4
                scored.append({"scroll": tgt.scroll, "vol_url": vol_url, "spacing_um": tgt.pixel_size_um, "origin_zyx": [z0, y0, x0], "center_zyx": [z0 + 64, y0 + 64, x0 + 64], "vit_p995": round(p995, 4), "vit_med": round(med, 4), "triage_score": round(score, 4)})
        scored.sort(key=lambda r: r["triage_score"], reverse=True)
        if scored:
            top = scored[0]
            stage1_winners.append(top)
            print(f"  [Stage 1 {tgt.scroll:10s}] {len(scored):2d} cubes in {time.time()-ts:4.1f}s | TOP center={top['center_zyx']} vit_p995={top['vit_p995']:.3f} med={top['vit_med']:.3f} score={top['triage_score']:.3f}")

    del m_vit, ld
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: Full Plinius-3D-v5 (224^3) + Structure-Tensor Auto-Flattening + Reader-V4 + Argus-V3 on Top Hotspot per Scroll!
    print(f"\n=== STAGE 2: FULL PLINIUS-3D-v5 + 2D VERIFICATION ON {len(stage1_winners)} SCROLL WINNERS ===")
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    import matplotlib.pyplot as plt  # type: ignore

    # Keep a single persistent PliniusV5Engine across all 6 Stage-2 slabs!
    from plinius_infer import PliniusV5Engine, _resolve_member_paths  # type: ignore

    member_paths = _resolve_member_paths(release_dir=release_dir, hf_repo=None, drive_root=None, ckpt_dir=ckpt_dir)
    engine = PliniusV5Engine(mode="v5", member_paths=member_paths, ckpt_dir=ckpt_dir)

    final_records: list[dict[str, Any]] = []
    target_map = {t.scroll: t for t in TARGET_SCROLLS}

    for rank_i, win in enumerate(stage1_winners):
        ts = time.time()
        scroll = win["scroll"]
        tgt = target_map[scroll]
        Z, Y, X = tgt.shape_zyx
        cz, cy, cx = win["center_zyx"]
        slab_D, slab_H, slab_W = 256, 384, 384
        z0 = ((max(32, min(cz - slab_D // 2, Z - slab_D - 32))) // 4) * 4
        y0 = ((max(32, min(cy - slab_H // 2, Y - slab_H - 32))) // 4) * 4
        x0 = ((max(32, min(cx - slab_W // 2, X - slab_W - 32))) // 4) * 4

        arr_ct = _open_s3_zarr_retry(win["vol_url"], resolution=0)
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        prob_v5, crop_mm, _ = infer_plinius_volume(ct_slab, mode="v5", spacing_um=tgt.pixel_size_um, output_stride=2, engine=engine)

        sv17, p3_sheet, loc_peak = _extract_structure_tensor_tangent_patch(ct_slab, prob_v5, patch_hw=352)
        ct_mid = sv17[8]

        # Pad sv17 gently to >= 384x384? infer_2d_reader_both_directions handles smaller patches via reflect padding automatically!
        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype, overlap=0.5)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype, overlap=0.5)
        r4_b, r4_o, r4_dir = _pick_best_dir(r4_f, r4_r, ct_mid, p3_sheet)
        a3_b, a3_o, a3_dir = _pick_best_dir(a3_f, a3_r, ct_mid, p3_sheet)

        v5_p995, v5_med = float(np.percentile(p3_sheet, 99.5)), float(np.median(p3_sheet))
        r4_p995, r4_pol = float(np.percentile(r4_b, 99.5)), float(np.percentile(r4_b, 99.5) - np.percentile(r4_o, 99.5))
        a3_p995, a3_pol = float(np.percentile(a3_b, 99.5)), float(np.percentile(a3_b, 99.5) - np.percentile(a3_o, 99.5))
        tri = np.cbrt(np.clip(p3_sheet, 0.0, 1.0) * np.clip(r4_b, 0.0, 1.0) * np.clip(a3_b, 0.0, 1.0)).astype(np.float32)
        tri_p995 = float(np.percentile(tri, 99.5))
        r_3d_r4 = float(np.corrcoef(p3_sheet.ravel(), r4_b.ravel())[0, 1]) if (p3_sheet.std() > 1e-4 and r4_b.std() > 1e-4) else 0.0
        r_r4_a3 = float(np.corrcoef(r4_b.ravel(), a3_b.ravel())[0, 1]) if (r4_b.std() > 1e-4 and a3_b.std() > 1e-4) else 0.0

        fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), dpi=150)
        axes[0, 0].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
        axes[0, 0].set_title(f"{scroll} Auto-Flattened CT (Zero Lasagna!) | peak={[z0+int(loc_peak[0]), y0+int(loc_peak[1]), x0+int(loc_peak[2])]}", fontsize=9.5, fontweight="bold")
        axes[0, 1].imshow(prob_v5.max(axis=0), cmap="magma", vmin=0.0, vmax=0.85)
        axes[0, 1].set_title(f"Plinius-3D-v5 Raw 3D MIP ({crop_mm:.2f} mm) | p995={np.quantile(prob_v5,0.995):.3f}", fontsize=9.5)
        axes[0, 2].imshow(p3_sheet, cmap="magma", vmin=0.0, vmax=0.85)
        axes[0, 2].set_title(f"1) Plinius-3D-v5 on Tangent Sheet | p995={v5_p995:.3f} med={v5_med:.3f}", fontsize=9.5, fontweight="bold")
        axes[1, 0].imshow(r4_b, cmap="gray", vmin=0.0, vmax=0.85)
        axes[1, 0].set_title(f"2) Reader-V4 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.3f}", fontsize=9.5)
        axes[1, 1].imshow(a3_b, cmap="gray", vmin=0.0, vmax=0.90)
        axes[1, 1].set_title(f"3) Argus-V3 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.3f} | r(R4,A3)={r_r4_a3:+.2f}", fontsize=9.5)
        axes[1, 2].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
        axes[1, 2].imshow(np.ma.masked_where(tri < 0.25, tri), cmap="inferno", vmin=0.25, vmax=0.75, alpha=0.82)
        axes[1, 2].set_title(f"3-Way Consensus Overlay | tri_p995={tri_p995:.3f} r(3D,R4)={r_3d_r4:+.2f}", fontsize=9.5, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A NON-LASAGNA PURE-3D DISCOVERY — {scroll} ({tgt.pixel_size_um} um, {tgt.energy_keV:.0f} keV)", fontsize=12, fontweight="bold")
        plt.tight_layout(h_pad=1.6, w_pad=0.8)
        plt.subplots_adjust(top=0.92)
        png_p = out_dir / f"NONLASAGNA_V5_{scroll}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec = {
            "scroll": scroll,
            "world_peak_zyx": [z0 + int(loc_peak[0]), y0 + int(loc_peak[1]), x0 + int(loc_peak[2])],
            "stage1_vit_p995": win["vit_p995"],
            "v5_sheet_p995": round(v5_p995, 4),
            "v5_sheet_med": round(v5_med, 4),
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "tri_p995": round(tri_p995, 4),
            "r_3d_r4": round(r_3d_r4, 3),
            "r_r4_a3": round(r_r4_a3, 3),
            "png": str(png_p),
            "elapsed_s": round(time.time() - ts, 1),
        }
        final_records.append(rec)
        print(f"  [DONE {scroll:10s}] tri={tri_p995:.3f} | v5={v5_p995:.3f} R4={r4_p995:.3f}(pol={r4_pol:+.2f}) A3={a3_p995:.3f}(pol={a3_pol:+.2f}) | r34={r_3d_r4:+.2f} rRA={r_r4_a3:+.2f} | {rec['elapsed_s']}s")
        del ct_slab, prob_v5, sv17
        gc.collect()
        torch.cuda.empty_cache()

    final_records.sort(key=lambda r: r["tri_p995"] * (0.5 + max(0.0, r["r_3d_r4"]) + max(0.0, r["r_r4_a3"])), reverse=True)
    out_json = out_dir / "NONLASAGNA_PURE3D_SWEEP.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "records": final_records}, indent=2), encoding="utf-8")
    print(f"\n=== NON-LASAGNA PURE-3D SWEEP COMPLETE ({time.time()-t0:.1f}s) | Saved {out_json} ===")


if __name__ == "__main__":
    main()
