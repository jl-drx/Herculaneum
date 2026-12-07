"""Track A v17A (acc1) — $50,000 First Letters Prize:
PHerc1203 `2.403 um / 77 keV` Full-Volume 3D Metal Detector -> Proper `L2 -> 4.806 um (L1)` High-Res Unwrapping!

Why v17A is our highest-resolution First Letters shot:
  - `PHerc1203` (`20260319130212-2.403um-0.2m-77keV-masked.zarr`, 0 public segments!) is the ONLY
    official `first-letters-2027` scroll with a `2.4 um / 77 keV` synchrotron scan (4x sharper than
    every `8.64/9.36 um` scroll, AND 77 keV matches `Reader-V4` + `Argus-V3`'s exact sweet spot!).
  - In v16A, `Plinius-Dino-v6` stayed clean and dark (`med = 0.17`) on `PHerc1203_2p4um` (`L2 = 9.612 um`)
    and lit up sparse, localized `0.83-0.87` hot islands — Stage 2 only missed (`lock = 0%`) because
    `PHerc1203_2p4um`'s `surface-prediction-zarr` stops at `L2` (`3785 x 6624 x 6624`), NOT `L1`.
  - v17A fixes that cleanly:
      1. Scans 5 full 360-deg axial cross-sections (`z_L2 = 750, 1300, 1892, 2480, 3030`) across 100%
         of all wraps using `Plinius-Dino-v6` (`~5 min` total!).
      2. Picks the Top 8 distinct localized 3D ink islands (`min_sep >= 320 px` @ L2).
      3. Traces sub-voxel `surface-m7` cleanly at `L2` (`9.612 um`, 100% aligned with `surface-prediction-zarr`!),
         smoothly upsamples the traced surface `2x` via cubic/bilinear interpolation to `L1` (`4.806 um`,
         `1024 x 1152` px = `4.9 x 5.5 mm` crisp 2x sharper papyrus fibers!), extracts true `4.806 um`
         `SV17` surface stacks, and reads EVERY island with:
           * `Plinius-Dino-v6` 3D (`dn in {-2, 0, +2}` autofocus)
           * `Reader-V4` (77 keV sweet spot!)
           * `Argus-V3` (77 keV sweet spot!)
           * 3-Way Consensus + VC3D `tifxyz` export + full-res 6-panel proof sheets!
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
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _eval_sheet_tiles_tight, _pick_best_2d_dir  # type: ignore
from run_track_a_v16_volumetric_metal_detector_colab import (  # type: ignore
    _calibrate_dino_prob,
    _open_matching_surf_zarr,
    _pick_s3_url,
    _pick_top_distinct_peaks,
    _scan_full_cross_section_3d,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v17A: PHerc1203 2.403um 5-Slab 3D Metal Detector -> 4.8um Unwrap")
    parser.add_argument("--dino-ckpt", type=Path, default=Path("/content/plinius_dino_9p6um_v6.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v17a_pherc1203_2p4um"))
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    scroll, vol_id = "PHerc1203", "20260319130212"
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v17A: PHerc1203 2.403um/77keV 5-SLAB 3D METAL DETECTOR -> 4.8um UNWRAP | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets(scroll, vol_id)
    ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
    surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
    arr_ct_l2 = open_s3_zarr_array(ct_url, resolution=2)  # 9.612 um!
    arr_ct_l1 = open_s3_zarr_array(ct_url, resolution=1)  # 4.806 um!
    arr_sf_l2 = _open_matching_surf_zarr(surf_url, tuple(int(v) for v in arr_ct_l2.shape))
    Z2, Y2, X2 = (min(int(arr_ct_l2.shape[i]), int(arr_sf_l2.shape[i])) for i in range(3))
    Z1, Y1, X1 = (int(v) for v in arr_ct_l1.shape)
    print(f"Opened PHerc1203_2p4um: L2={(Z2, Y2, X2)} (9.612um) | L1={(Z1, Y1, X1)} (4.806um)", flush=True)

    dino_base = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    ld = load_dinovol_backbone(dino_base, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    md.load_state_dict(torch.load(args.dino_ckpt, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    md.eval()

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)

    # ---------------- STAGE 1: 5 FULL 360-DEG AXIAL CROSS-SECTIONS AT L2 (9.612 um) ----------------
    z_list = [int(np.clip(round(Z2 * f), 128, Z2 - 129)) for f in (0.20, 0.35, 0.50, 0.65, 0.80)]
    all_cubes: list[dict[str, Any]] = []
    hm_panels: list[tuple[int, np.ndarray, np.ndarray, list[dict[str, Any]]]] = []
    for zc in z_list:
        tz = time.time()
        ct_ov, hmap, cubes = _scan_full_cross_section_3d(arr_ct_l2, arr_sf_l2, zc, md, device, amp_dtype, stride_xy=160)
        all_cubes.extend(cubes)
        hm_panels.append((zc, ct_ov, hmap, cubes))
        max_p98 = max((c["p98"] for c in cubes), default=0.0)
        n_hot = sum(1 for c in cubes if c["p98"] >= 0.65)
        print(f"  [STAGE 1 z_L2={zc:4d}] scanned {len(cubes):4d} papyrus cubes | max_p98={max_p98:.3f} (hot>=0.65: {n_hot:3d}) | {time.time()-tz:.1f}s", flush=True)

    peaks = _pick_top_distinct_peaks(all_cubes, n_peaks=args.top_k, min_sep_xy=320)

    # Render 5-Slab 360-deg Heatmap!
    fig_h, ax_h = plt.subplots(1, len(hm_panels), figsize=(6 * len(hm_panels), 6), dpi=130)
    for ax, (zc, ct_ov, hmap, cubes) in zip(ax_h, hm_panels):
        lo, hi = np.percentile(ct_ov[ct_ov > 0], [2, 98]) if np.any(ct_ov > 0) else (0, 200)
        ax.imshow(ct_ov, cmap="gray", vmin=lo, vmax=hi)
        ov = np.ma.masked_where(hmap < 0.35, hmap)
        ax.imshow(ov, cmap="inferno", alpha=0.72, vmin=0.25, vmax=max(0.75, float(hmap.max())))
        for pi, pk in enumerate(peaks, 1):
            if abs(pk["z"] - zc) < 128:
                ax.scatter([pk["x"] / 4.0], [pk["y"] / 4.0], s=140, facecolors="none", edgecolors="#22c55e", linewidths=2.5)
                ax.text(pk["x"] / 4.0 + 14, pk["y"] / 4.0, f"#{pi} ({pk['p98']:.2f})", color="#22c55e", fontsize=9, fontweight="bold")
        ax.set_title(f"z_L2={zc} | max={float(hmap.max()):.2f}", fontsize=9, fontweight="bold")
        ax.axis("off")
    plt.suptitle("TRACK A v17A: PHerc1203 (2.403um / 77keV) — 5-SLAB 3D METAL DETECTOR HEATMAP", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_h.savefig(out_dir / "V17A_PHERC1203_2P4UM_5SLAB_HEATMAP.png", bbox_inches="tight")
    plt.close(fig_h)

    # ---------------- STAGE 2: PROPER L2 SURFACE TRACE -> 2x UPSAMPLE TO 4.806 um (L1) UNWRAP! ----------------
    print(f"\n=== STAGE 2: PROPER L2 -> 4.806 um (L1) HIGH-RES UNWRAP ON TOP {len(peaks)} LOCALIZED HOT ISLANDS ===", flush=True)
    u2, v2 = 512, 576      # 4.92 x 5.54 mm at L2 (9.612 um/px)
    u1, v1 = u2 * 2, v2 * 2  # 1024 x 1152 at crisp L1 (4.806 um/px)!
    slab_D2, slab_H2, slab_W2 = 576, 672, 672
    results: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    for pi, pk in enumerate(peaks, 1):
        tu = time.time()
        tag = f"PHerc1203_2p4um_P{pi}_z{pk['z']}"
        pz2, py2, px2 = int(pk["z"]), int(pk["y"]), int(pk["x"])
        z0 = max(0, min(pz2 - slab_D2 // 2, Z2 - slab_D2))
        y0 = max(0, min(py2 - slab_H2 // 2, Y2 - slab_H2))
        x0 = max(0, min(px2 - slab_W2 // 2, X2 - slab_W2))

        ct_l2_slab = np.asarray(arr_ct_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        sf_l2_slab = np.asarray(arr_sf_l2[z0 : z0 + slab_D2, y0 : y0 + slab_H2, x0 : x0 + slab_W2], dtype=np.uint8)
        lz2 = int(np.clip(pz2 - z0, 32, slab_D2 - 33))
        ly2 = int(np.clip(py2 - y0, 32, slab_H2 - 33))
        lx2 = int(np.clip(px2 - x0, 32, slab_W2 - 33))
        win = sf_l2_slab[lz2, max(0, ly2 - 16) : ly2 + 17, max(0, lx2 - 16) : lx2 + 17]
        if win.size > 0 and int(win.max()) >= 45:
            dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
            ly2 = max(0, ly2 - 16) + int(dy_s)
            lx2 = max(0, lx2 - 16) + int(dx_s)

        # Trace cleanly at L2 (100% aligned with surface-prediction-zarr!)
        surf_l2, nrm_l2, ct_sheet_l2, qa = trace_subvoxel_sheet_m7(
            sf_l2_slab, ct_l2_slab, seed_zyx_local=(lz2, ly2, lx2), u_len=u2, v_len=v2
        )
        flat_l2 = compute_flat_jacobian_mask_m7(surf_l2)

        # 1) Dense Plinius-Dino-v6 3D on L2 traced sheet (dn in {-2, 0, +2} autofocus!)
        face_probs: dict[float, np.ndarray] = {}
        for dn in (-2.0, 0.0, 2.0):
            pf = surf_l2.copy()
            pf[:, :, 1] = np.clip(pf[:, :, 1] + dn * nrm_l2[:, :, 0], 2.0, slab_H2 - 3.0)
            pf[:, :, 2] = np.clip(pf[:, :, 2] + dn * nrm_l2[:, :, 1], 2.0, slab_W2 - 3.0)

            def _fd(cube: np.ndarray, lp: np.ndarray) -> np.ndarray:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    return md.forward_ink(
                        torch.from_numpy(cube.astype(np.float32) / 255.0).unsqueeze(0).to(device),
                        [torch.from_numpy(lp).to(device)],
                    ).float().cpu().numpy()

            lg_d = _eval_sheet_tiles_tight(ct_l2_slab, pf, 128, 104, _fd)
            face_probs[dn] = _calibrate_dino_prob(lg_d)
        best_dn = max((-2.0, 0.0, 2.0), key=lambda dn: float(np.percentile(face_probs[dn], 99.5)))
        p3d_l1 = cv2.resize(face_probs[best_dn], (v1, u1), interpolation=cv2.INTER_LINEAR)
        del ct_l2_slab, sf_l2_slab
        gc.collect()

        # 2) Upsample L2 world surface smoothly 2x -> L1 (4.806 um) & read tight L1 CT box!
        surf_w_l1 = np.zeros((u1, v1, 3), dtype=np.float32)
        for ch, off2 in enumerate((z0, y0, x0)):
            surf_w_l1[:, :, ch] = cv2.resize((surf_l2[:, :, ch] + float(off2)) * 2.0, (v1, u1), interpolation=cv2.INTER_LINEAR)
        nrm_l1 = np.zeros((u1, v1, 2), dtype=np.float32)
        nrm_l1[:, :, 0] = cv2.resize(nrm_l2[:, :, 0], (v1, u1), interpolation=cv2.INTER_LINEAR)
        nrm_l1[:, :, 1] = cv2.resize(nrm_l2[:, :, 1], (v1, u1), interpolation=cv2.INTER_LINEAR)
        nn = np.sqrt(nrm_l1[:, :, 0] ** 2 + nrm_l1[:, :, 1] ** 2) + 1e-6
        nrm_l1 /= nn[:, :, None]
        flat_l1 = cv2.resize(flat_l2.astype(np.uint8), (v1, u1), interpolation=cv2.INTER_NEAREST) > 0

        # Tight L1 bounding box for 17-slice 4.806 um SV17 extraction (<500 MB RAM!)
        lz0 = max(0, int(np.floor(surf_w_l1[:, :, 0].min())) - 12)
        lz1 = min(Z1, int(np.ceil(surf_w_l1[:, :, 0].max())) + 13)
        ly0 = max(0, int(np.floor(surf_w_l1[:, :, 1].min())) - 24)
        ly1 = min(Y1, int(np.ceil(surf_w_l1[:, :, 1].max())) + 25)
        lx0 = max(0, int(np.floor(surf_w_l1[:, :, 2].min())) - 24)
        lx1 = min(X1, int(np.ceil(surf_w_l1[:, :, 2].max())) + 25)
        ct_l1_box = np.asarray(arr_ct_l1[lz0:lz1, ly0:ly1, lx0:lx1], dtype=np.uint8)

        surf_loc_l1 = surf_w_l1.copy()
        surf_loc_l1[:, :, 0] -= float(lz0)
        surf_loc_l1[:, :, 1] -= float(ly0)
        surf_loc_l1[:, :, 2] -= float(lx0)
        sv17_l1 = extract_surface_volume_17(ct_l1_box, surf_loc_l1, nrm_l1)
        ct_sheet_l1 = sv17_l1[8]
        del ct_l1_box
        gc.collect()

        # 3) Read crisp 4.806 um (77 keV!) SV17 with Reader-V4 + Argus-V3!
        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17_l1, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17_l1, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, flat_l1, ct_sheet_l1)
        a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, flat_l1, ct_sheet_l1)

        pm = flat_l1 if int(flat_l1.sum()) > 200 else np.ones_like(flat_l1, dtype=bool)
        p3d_p995 = float(np.percentile(p3d_l1[pm], 99.5))
        p3d_med = float(np.median(p3d_l1[pm]))
        r_34 = float(np.corrcoef(p3d_l1[pm], r4_b[pm])[0, 1]) if pm.sum() > 200 else 0.0
        r_ra = float(np.corrcoef(r4_b[pm], a3_b[pm])[0, 1]) if pm.sum() > 200 else 0.0
        if not np.isfinite(r_34): r_34 = 0.0
        if not np.isfinite(r_ra): r_ra = 0.0
        tri = np.cbrt(np.clip(p3d_l1 * r4_b * a3_b, 0.0, 1.0)) * flat_l1.astype(np.float32)
        tri_p995 = float(np.percentile(tri[pm], 99.5))
        score = 100.0 * tri_p995 * (0.4 + 2.0 * max(0.0, r_34) + 0.6 * max(0.0, r_ra) + 0.5 * max(0.0, r4_pol))

        export_tifxyz_mesh(out_dir / f"tifxyz_{tag}", surf_w_l1, voxel_size_um=4.806, scale=0.05, uuid=tag)

        fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet_l1, [2, 98])
        axes[0, 0].imshow(ct_sheet_l1, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(2000.0 / 4.806))  # 2 mm bar on 5 mm sheet!
        axes[0, 0].plot([32, 32 + sb_px], [u1 - 32, u1 - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u1 - 52, "2 mm (4.81 um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{tag} CT | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(p3d_l1, cmap="inferno", vmin=0.0, vmax=max(0.55, p3d_p995))
        axes[0, 1].set_title(f"1) Plinius-Dino-v6 3D (dn={best_dn:+.0f}) | p995={p3d_p995:.3f} med={p3d_med:.2f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(r4_b, cmap="gray", vmin=0.0, vmax=max(0.55, r4_p995))
        axes[0, 2].set_title(f"2) Reader-V4 4.8um ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(a3_b, cmap="gray", vmin=0.0, vmax=max(0.55, a3_p995))
        axes[1, 0].set_title(f"3) Argus-V3 4.8um ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(tri, cmap="inferno", vmin=0.0, vmax=max(0.50, tri_p995))
        axes[1, 1].set_title(f"3-Way Consensus | p995={tri_p995:.3f} r(3D,R4)={r_34:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(ct_sheet_l1, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(tri < max(0.28, 0.52 * tri_p995), tri)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, tri_p995))
        axes[1, 2].set_title(f"Overlay | Score={score:.1f} | r(R4,A3)={r_ra:+.2f}", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v17A PHerc1203 (2.403um / 77keV -> 4.8um UNWRAP) — {tag}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V17A_P1203_{int(round(score)):03d}_P{pi}_z{pk['z']}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        rec = {
            "tag": tag, "peak_l2": pk, "qa": qa, "p3d_p995": round(p3d_p995, 4), "p3d_med": round(p3d_med, 4),
            "r4_p995": round(r4_p995, 4), "r4_pol": round(r4_pol, 4), "r4_dir": r4_dir,
            "a3_p995": round(a3_p995, 4), "a3_pol": round(a3_pol, 4), "a3_dir": a3_dir,
            "r_3d_r4": round(r_34, 4), "r_r4_a3": round(r_ra, 4), "tri_p995": round(tri_p995, 4),
            "score": round(score, 2), "png": png_p.name, "elapsed_s": round(time.time() - tu, 1),
        }
        results.append(rec)
        thumbs.append((tag, cv2.resize(p3d_l1, (288, 256)), cv2.resize(r4_b, (288, 256)), f"S={score:.1f} 3D={p3d_p995:.2f}(m={p3d_med:.2f}) R4={r4_p995:.2f}({r4_pol:+.2f}) r={r_34:+.2f}"))
        print(
            f"  [P{pi}/{len(peaks)} {tag:22s}] S={score:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | "
            f"3D={p3d_p995:.3f}(m={p3d_med:.2f}) R4={r4_p995:.3f}({r4_pol:+.2f}) A3={a3_p995:.3f} | r(3D,R4)={r_34:+.2f} r(R4,A3)={r_ra:+.2f} | {rec['elapsed_s']:.1f}s",
            flush=True,
        )
        del sv17_l1
        gc.collect()

    # Save 8-row contact sheet!
    fig_c, ax_c = plt.subplots(len(thumbs), 2, figsize=(11, 3.1 * len(thumbs)), dpi=120)
    if len(thumbs) == 1:
        ax_c = ax_c[None, :]
    for ri, (tag, t3d, tr4, sub) in enumerate(thumbs):
        ax_c[ri, 0].imshow(t3d, cmap="inferno", vmin=0.0, vmax=max(0.55, float(np.percentile(t3d, 99.5))))
        ax_c[ri, 0].set_title(f"{tag} — Plinius-Dino-v6 3D", fontsize=8, fontweight="bold")
        ax_c[ri, 1].imshow(tr4, cmap="gray", vmin=0.0, vmax=max(0.55, float(np.percentile(tr4, 99.5))))
        ax_c[ri, 1].set_title(sub, fontsize=8, fontweight="bold")
        ax_c[ri, 0].axis("off"); ax_c[ri, 1].axis("off")
    plt.suptitle("TRACK A v17A: PHerc1203 (2.403um / 77keV -> 4.8um) ALL 8 LOCALIZED 3D HOT ISLANDS", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig_c.savefig(out_dir / "V17A_PHERC1203_2P4UM_ALL8.png", bbox_inches="tight")
    plt.close(fig_c)

    results.sort(key=lambda r: r["score"], reverse=True)
    (out_dir / "V17A_PHERC1203_2P4UM_RANKED.json").write_text(
        json.dumps({"results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v17A COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
