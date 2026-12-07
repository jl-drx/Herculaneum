"""Track A v14B (acc2) — Native 113/116 keV Re-Read & Depth-Focus Forensics on PHerc0358!

Deploys our newly trained native 113/116 keV surface reader (`plinius_surface_116kev.pt` from v13B!)
directly onto our strongest First Letters candidate (`PHerc0358_z4423` wraps `+22`, `+44`, `+66`, `+88`,
`+110` AND the vertical column directly above/below `wrap_wp22`) to answer two decisive questions:
  1. Do the 3 parallel ~3 mm-spaced horizontal bands on `wrap_wp22` (v13C TriScore=75.7) and `wrap_wp44`
     (TriScore=70.6) sharpen into crisp Greek letterforms under native `Plinius-Surface-116keV`, or
     wash out as non-ink wrap-grazing / fiber density bands?
  2. Depth-Focus Physical Test (`dn = -4, -2, 0, +2, +4` vox along the exact surface normal):
     True ink lives on a single crisp recto plane (`dn = 0` or `+-1`) and drops sharply by `dn = +-3..4`;
     a wrap-grazing / sheet-interface artifact drifts laterally as `dn` shifts!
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
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    step_to_distinct_wrap_m7,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _pick_best_2d_dir  # type: ignore


def _pick_s3_url(urls: list[str]) -> str:
    for u in urls:
        if "samples/" not in u:
            return u.rstrip("/")
    return urls[0].rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v14B: PHerc0358 Native 116keV Re-Read + Depth Focus")
    parser.add_argument("--s116-ckpt", type=Path, default=Path("/content/plinius_surface_116kev.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v14b_pherc0358_native"))
    args = parser.parse_args()

    t0 = time.time()
    scroll, vol_id, sp_um = "PHerc0358", "20250821151737", 9.362
    main_seed = (4423, 5012, 3392)
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v14B: PHerc0358 NATIVE 113/116 keV RE-READ + DEPTH FOCUS | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets(scroll, vol_id)
    arr_ct = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["ome-zarr"]), resolution=0)
    arr_surf = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"]), resolution=0)
    Z, Y, X = (int(v) for v in arr_ct.shape)
    print(f"Opened {scroll} shape={(Z, Y, X)}", flush=True)

    # Step cleanly outward along surface normal from main_seed to get wrap_wp22, +44, +66, +88, +110
    sz, sy, sx = main_seed
    ref_D, ref_H, ref_W = 256, 640, 640
    rz0, ry0, rx0 = max(0, sz - ref_D // 2), max(0, sy - ref_H // 2), max(0, sx - ref_W // 2)
    ref_s = np.asarray(arr_surf[rz0 : rz0 + ref_D, ry0 : ry0 + ref_H, rx0 : rx0 + ref_W], dtype=np.uint8)

    wrap_map: dict[str, tuple[int, int, int]] = {}
    for tag_w, dn_w in (("wrap_wp22", 22), ("wrap_wp44", 44), ("wrap_wp66", 66), ("wrap_wp88", 88), ("wrap_wp110", 110)):
        _, sy_w, sx_w = step_to_distinct_wrap_m7(ref_s, sz - rz0, sy - ry0, sx - rx0, shift_vox=float(dn_w))
        wrap_map[tag_w] = (sz, int(ry0 + sy_w), int(rx0 + sx_w))
    del ref_s
    gc.collect()

    wp22_z, wp22_y, wp22_x = wrap_map["wrap_wp22"]
    sheet_plan: list[tuple[str, tuple[int, int, int], bool]] = [
        ("wrap_wp22", wrap_map["wrap_wp22"], True),    # depth-focus test!
        ("wrap_wp44", wrap_map["wrap_wp44"], True),    # depth-focus test!
        ("wrap_wp66", wrap_map["wrap_wp66"], False),
        ("wrap_wp88", wrap_map["wrap_wp88"], False),
        ("wrap_wp110", wrap_map["wrap_wp110"], False),
        ("wp22_up820_z3603", (3603, wp22_y, wp22_x), False),
        ("wp22_dn820_z5243", (5243, wp22_y, wp22_x), False),
    ]

    # Load 3 readers: Zero-Shot Reader-V4, Zero-Shot Argus-V3, and Native Plinius-Surface-116keV!
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_s116, ps_s116, nm_s116 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    ckpt_s116 = torch.load(args.s116_ckpt, map_location="cpu", weights_only=False)
    m_s116.load_state_dict(ckpt_s116["model_state_dict"], strict=True)
    m_s116.eval()
    print(f"Loaded Plinius-Surface-116keV from {args.s116_ckpt} (val={ckpt_s116.get('val_metrics', {})})", flush=True)

    slab_D, slab_H, slab_W = 1024, 1088, 1088
    u_len, v_len = 960, 1024  # 9.0 x 9.6 mm = 0.86 cm^2
    results: list[dict[str, Any]] = []
    overview_rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []

    for idx_p, (tag, seed_w, do_depth) in enumerate(sheet_plan, 1):
        ts = time.time()
        pz, py, px = seed_w
        z0 = max(0, min(pz - slab_D // 2, Z - slab_D))
        y0 = max(0, min(py - slab_H // 2, Y - slab_H))
        x0 = max(0, min(px - slab_W // 2, X - slab_W))
        ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
        lz = int(np.clip(pz - z0, 48, slab_D - 49))
        ly = int(np.clip(py - y0, 48, slab_H - 49))
        lx = int(np.clip(px - x0, 48, slab_W - 49))
        win = surf_slab[lz, max(0, ly - 16) : ly + 17, max(0, lx - 16) : lx + 17]
        if win.size > 0 and int(win.max()) >= 50:
            dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - 16) + int(dy_s)
            lx = max(0, lx - 16) + int(dx_s)

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
        )
        flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

        r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
        a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
        s1_f, s1_r = infer_2d_reader_both_directions(m_s116, sv17, ps_s116, nm_s116, device=device, amp_dtype=amp_dtype)

        r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, flat_m, ct_sheet)
        a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, flat_m, ct_sheet)
        s1_b, s1_dir, s1_p995, s1_pol = _pick_best_2d_dir(s1_f, s1_r, flat_m, ct_sheet)

        pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
        fus = np.sqrt(np.clip(s1_b * a3_b, 0.0, 1.0)) * flat_m.astype(np.float32)
        fus_p995 = float(np.percentile(fus[pm], 99.5))
        s1_med = float(np.median(s1_b[pm]))
        r_s1_a3 = float(np.corrcoef(s1_b[pm], a3_b[pm])[0, 1]) if pm.sum() > 100 else 0.0
        r_s1_r4 = float(np.corrcoef(s1_b[pm], r4_b[pm])[0, 1]) if pm.sum() > 100 else 0.0
        if not np.isfinite(r_s1_a3): r_s1_a3 = 0.0
        if not np.isfinite(r_s1_r4): r_s1_r4 = 0.0

        # Save SV17 for top wraps so v14A's v2 ensemble can immediately re-score them locally/later!
        if tag in ("wrap_wp22", "wrap_wp44", "wrap_wp66"):
            np.savez_compressed(out_dir / f"SV17_PHerc0358_{tag}.npz", sv17=sv17, ct_sheet=ct_sheet, flat_m=flat_m)

        # Render full-res 6-panel proof for every sheet!
        fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
        lo_ct, hi_ct = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        sb_px = int(round(5000.0 / sp_um))
        axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
        axes[0, 0].text(32 + sb_px / 2, u_len - 50, f"5 mm ({sp_um:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"PHerc0358_{tag} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(r4_b, cmap="gray", vmin=0.0, vmax=max(0.55, r4_p995))
        axes[0, 1].set_title(f"Zero-Shot Reader-V4 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.2f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(a3_b, cmap="gray", vmin=0.0, vmax=max(0.55, a3_p995))
        axes[0, 2].set_title(f"Zero-Shot Argus-V3 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(s1_b, cmap="inferno", vmin=0.0, vmax=max(0.55, s1_p995))
        axes[1, 0].set_title(f"NATIVE Plinius-Surface-116keV ({s1_dir}) | p995={s1_p995:.3f} med={s1_med:.3f} pol={s1_pol:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(fus, cmap="inferno", vmin=0.0, vmax=max(0.50, fus_p995))
        axes[1, 1].set_title(f"Native 116keV x Argus-V3 Fusion | p995={fus_p995:.3f} r={r_s1_a3:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo_ct, vmax=hi_ct)
        ov = np.ma.masked_where(s1_b < max(0.30, 0.55 * s1_p995), s1_b)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, s1_p995))
        axes[1, 2].set_title(f"Native 116keV Overlay on CT | r(S116,R4)={r_s1_r4:+.2f}", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v14B PHerc0358 NATIVE 113/116 keV RE-READ — {tag}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V14B_PHerc0358_{idx_p:02d}_{tag}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        # Depth-Focus Physical Test (dn = -4, -2, 0, +2, +4 vox along exact surface normal!)
        depth_stats: dict[str, Any] = {}
        if do_depth:
            dns = (-4.0, -2.0, 0.0, 2.0, 4.0)
            fig_d, ax_d = plt.subplots(2, 5, figsize=(22, 8.5), dpi=130)
            H_s, W_s = ct_slab.shape[1], ct_slab.shape[2]
            for di, dn in enumerate(dns):
                shifted = surf_zyx.copy()
                shifted[:, :, 1] = np.clip(shifted[:, :, 1] + dn * surf_nrm[:, :, 0], 8.0, H_s - 9.0)
                shifted[:, :, 2] = np.clip(shifted[:, :, 2] + dn * surf_nrm[:, :, 1], 8.0, W_s - 9.0)
                sv_d = extract_surface_volume_17(ct_slab, shifted, surf_nrm)
                sf, sr = infer_2d_reader_both_directions(m_s116, sv_d, ps_s116, nm_s116, device=device, amp_dtype=amp_dtype)
                # Keep exact same direction as dn=0 so polarity is directly comparable!
                sp_d = sf if s1_dir == "fwd" else sr
                p995_d = float(np.percentile(sp_d[pm], 99.5))
                p95_d = float(np.percentile(sp_d[pm], 95.0))
                depth_stats[f"dn_{dn:+.0f}"] = {"p995": round(p995_d, 4), "p95": round(p95_d, 4)}
                ct_d = sv_d[8]
                ld, hd = np.percentile(ct_d, [2, 98])
                ax_d[0, di].imshow(ct_d, cmap="gray", vmin=ld, vmax=hd)
                ax_d[0, di].set_title(f"CT at dn={dn:+.0f} vox ({dn*sp_um:+.0f} um)", fontsize=9, fontweight="bold")
                ax_d[1, di].imshow(sp_d, cmap="inferno", vmin=0.0, vmax=max(0.55, s1_p995))
                ax_d[1, di].set_title(f"S116 ({s1_dir}) | p995={p995_d:.3f} p95={p95_d:.3f}", fontsize=9, fontweight="bold")
                ax_d[0, di].axis("off")
                ax_d[1, di].axis("off")
            plt.suptitle(f"TRACK A v14B DEPTH-FOCUS FORENSICS — PHerc0358_{tag} (True ink peaks sharply at one dn; grazing drifts!)", fontsize=12, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.94])
            fig_d.savefig(out_dir / f"V14B_PHerc0358_DEPTH_FOCUS_{tag}.png", bbox_inches="tight")
            plt.close(fig_d)

        rec = {
            "name": tag,
            "seed_world": [z0 + lz, y0 + ly, x0 + lx],
            "qa": qa,
            "r4_p995": round(r4_p995, 4),
            "r4_pol": round(r4_pol, 4),
            "r4_dir": r4_dir,
            "a3_p995": round(a3_p995, 4),
            "a3_pol": round(a3_pol, 4),
            "a3_dir": a3_dir,
            "s116_p995": round(s1_p995, 4),
            "s116_med": round(s1_med, 4),
            "s116_pol": round(s1_pol, 4),
            "s116_dir": s1_dir,
            "fus_p995": round(fus_p995, 4),
            "r_s116_a3": round(r_s1_a3, 4),
            "r_s116_r4": round(r_s1_r4, 4),
            "depth_stats": depth_stats,
            "png": png_p.name,
            "elapsed_s": round(time.time() - ts, 1),
        }
        results.append(rec)
        overview_rows.append((tag, cv2.resize(ct_sheet, (320, 300)), cv2.resize(r4_b, (320, 300)), cv2.resize(s1_b, (320, 300)), cv2.resize(fus, (320, 300)), rec))
        print(
            f"  [{idx_p}/7 {tag:18s}] lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% | "
            f"R4={r4_p995:.3f}({r4_pol:+.2f}) A3={a3_p995:.3f}({a3_pol:+.2f}) | "
            f"S116={s1_p995:.3f}(m={s1_med:.2f},pol={s1_pol:+.2f},{s1_dir}) FUS={fus_p995:.3f} r(S116,A3)={r_s1_a3:+.2f} | {rec['elapsed_s']:.1f}s",
            flush=True,
        )
        del ct_slab, surf_slab, sv17
        gc.collect()

    # Save 7-row summary contact sheet!
    fig_o, ax_o = plt.subplots(len(overview_rows), 4, figsize=(18, 3.0 * len(overview_rows)), dpi=125)
    for ri, (tag, ct_t, r4_t, s1_t, fu_t, rec) in enumerate(overview_rows):
        lo, hi = np.percentile(ct_t, [2, 98])
        ax_o[ri, 0].imshow(ct_t, cmap="gray", vmin=lo, vmax=hi)
        ax_o[ri, 0].set_title(f"{tag} CT (lock={rec['qa']['locked_frac']*100:.0f}%)", fontsize=8, fontweight="bold")
        ax_o[ri, 1].imshow(r4_t, cmap="gray", vmin=0, vmax=max(0.55, rec["r4_p995"]))
        ax_o[ri, 1].set_title(f"ZS R4={rec['r4_p995']:.2f} ({rec['r4_pol']:+.2f})", fontsize=8, fontweight="bold")
        ax_o[ri, 2].imshow(s1_t, cmap="inferno", vmin=0, vmax=max(0.55, rec["s116_p995"]))
        ax_o[ri, 2].set_title(f"Native S116={rec['s116_p995']:.2f} ({rec['s116_pol']:+.2f})", fontsize=8, fontweight="bold")
        ax_o[ri, 3].imshow(fu_t, cmap="inferno", vmin=0, vmax=max(0.50, rec["fus_p995"]))
        ax_o[ri, 3].set_title(f"S116xA3={rec['fus_p995']:.2f} r={rec['r_s116_a3']:+.2f}", fontsize=8, fontweight="bold")
        for c in range(4):
            ax_o[ri, c].axis("off")
    plt.suptitle("TRACK A v14B: PHerc0358 ALL 7 SHEETS — ZERO-SHOT vs NATIVE Plinius-Surface-116keV", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig_o.savefig(out_dir / "V14B_PHerc0358_OVERVIEW.png", bbox_inches="tight")
    plt.close(fig_o)

    (out_dir / "V14B_PHERC0358_NATIVE_RESULTS.json").write_text(
        json.dumps({"results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v14B PHerc0358 NATIVE RE-READ COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
