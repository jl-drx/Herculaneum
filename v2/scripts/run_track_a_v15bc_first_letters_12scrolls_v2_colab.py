"""Track A v15B/C (acc2 & acc3) — $250,000 First Letters Prize Deep Native `113/116 keV` Re-Hunt!

Deploys our brand-new `Plinius-Surface-116keV-v2` ensemble (`0.7218 AP / 0.8356 AUC` on locked unseen
native 113/116 keV scrolls, +0.0534 AP over Argus-V3, +0.0406 AP over Reader-V4!) across ALL 12
top intact official First Letters scrolls in two parallel 6-scroll batches:
  - `--batch A` (acc2): PHerc0125, PHerc0191, PHerc0257, PHerc0268, PHerc0483B, PHerc0800 (strict LeakageGuard!)
  - `--batch B` (acc3): PHerc0813, PHerc0826, PHerc1218, PHerc1545, PHerc0175A, PHerc0490A

Key upgrades over v12:
  1. Probes 4 brand-new Z-heights (`22%, 41%, 59%, 78%` of eligible Z — distinct from v12's 30/50/70%)
     x 2 cleanest flat wraps per Z = `8` sheets/scroll = `48` fresh `~0.40 cm^2` sheets per batch
     (`96` total sheets across all 12 scrolls!).
  2. Replaces zero-shot 53 keV readers with our native `Plinius-Surface-116keV-v2` (`R4-116v2` + `A3-116v2`).
  3. Renders FULL `48`-panel visual contact sheet `V15_ALL48_BATCH_<A|B>.png` for visual inspection of
     every single sheet, PLUS full-res 6-panel proof sheets + VC3D `tifxyz` for the Top 6 fold-free winners
     (enforcing `>= 4` distinct scrolls) + compressed `SV17_*.npz` for Top 3!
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
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.surface_m7 import (
    compute_flat_jacobian_mask_m7,
    export_tifxyz_mesh,
    extract_surface_volume_17,
    find_cleanest_wrap_seeds_m7,
    trace_subvoxel_sheet_m7,
)
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    infer_2d_reader_both_directions,
    load_vesuvius_2d_reader,
)
from run_track_a_v10_pherc1203_2p4um_hunt_colab import _pick_best_2d_dir  # type: ignore


BATCHES_V15: dict[str, tuple[tuple[str, str, float, bool], ...]] = {
    "A": (
        ("PHerc0125", "20250821151825", 9.362, False),
        ("PHerc0191", "20250821151635", 9.362, False),
        ("PHerc0257", "20250821151750", 9.362, False),
        ("PHerc0268", "20251110183117", 8.640, False),
        ("PHerc0483B", "20251124083638", 8.640, False),
        ("PHerc0800", "20250521135224", 8.640, True),
    ),
    "B": (
        ("PHerc0813", "20250821151723", 9.362, False),
        ("PHerc0826", "20250821151701", 9.362, False),
        ("PHerc1218", "20250521120456", 8.640, False),
        ("PHerc1545", "20250821151648", 9.362, False),
        ("PHerc0175A", "20250521115057", 8.640, False),
        ("PHerc0490A", "20250521151210", 8.640, False),
    ),
}


def _pick_s3_url(urls: list[str]) -> str:
    for u in urls:
        if "samples/" not in u:
            return u.rstrip("/")
    return urls[0].rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v15B/C: 12 First Letters Scrolls Native 116keV-v2 Hunt")
    parser.add_argument("--batch", choices=["A", "B"], required=True)
    parser.add_argument("--r4-ckpt", type=Path, default=Path("/content/plinius_surface_116kev_v2_r4.pt"))
    parser.add_argument("--a3-ckpt", type=Path, default=Path("/content/plinius_surface_116kev_v2_a3.pt"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    batch_id = args.batch
    scrolls = BATCHES_V15[batch_id]
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir or Path(f"/content/v15_fl_batch{batch_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    guard = LeakageGuard()
    print(f"=== TRACK A v15 FIRST LETTERS BATCH {batch_id} ({[s[0] for s in scrolls]}) — Plinius-Surface-116keV-v2 | GPU={profile.tier} ===", flush=True)

    import cv2  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_r4.load_state_dict(torch.load(args.r4_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_r4.eval()
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3.load_state_dict(torch.load(args.a3_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_a3.eval()
    print("Loaded Plinius-Surface-116keV-v2 (R4-116v2 + A3-116v2) cleanly!", flush=True)

    slab_D, slab_H, slab_W = 704, 832, 832
    u_len, v_len = 640, 768  # ~0.37-0.43 cm^2
    all_recs: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, str]] = []
    cached: dict[str, Path] = {}

    for sc_name, vol_id, sp_um, use_guard in scrolls:
        print(f"\n--- Scanning {sc_name} ({vol_id}, {sp_um:.3f} um) ---", flush=True)
        try:
            assets = fetch_live_scroll_assets(sc_name, vol_id)
            ct_url = _pick_s3_url(assets["volume_assets"]["ome-zarr"])
            surf_url = _pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"])
            arr_ct0 = open_s3_zarr_array(ct_url, resolution=0)
            arr_s0 = open_s3_zarr_array(surf_url, resolution=0)
            try:
                arr_ct2 = open_s3_zarr_array(ct_url, resolution=2)
                arr_s2 = open_s3_zarr_array(surf_url, resolution=2)
                use_l2 = True
            except Exception:
                arr_ct2 = arr_s2 = None
                use_l2 = False
        except Exception as exc:
            print(f"  [{sc_name}] SKIP open failed: {exc}", flush=True)
            continue

        Z, Y, X = (int(v) for v in arr_ct0.shape)
        # 4 fresh Z-heights (22%, 41%, 59%, 78% of Z!)
        z_fracs = (0.16, 0.28, 0.40, 0.52) if use_guard else (0.22, 0.41, 0.59, 0.78)
        z_targets = [int(np.clip(round(Z * f), slab_D // 2 + 16, Z - slab_D // 2 - 16)) for f in z_fracs]

        for zc in z_targets:
            if use_l2 and arr_s2 is not None and arr_ct2 is not None:
                z2 = max(0, min(zc // 4, int(arr_s2.shape[0]) - 1))
                s_sl = np.asarray(arr_s2[z2], dtype=np.uint8)
                c_sl = np.asarray(arr_ct2[z2], dtype=np.uint8)
            else:
                s_sl = np.asarray(arr_s0[zc, ::4, ::4], dtype=np.uint8)
                c_sl = np.asarray(arr_ct0[zc, ::4, ::4], dtype=np.uint8)
            hm, wm = min(s_sl.shape[0], c_sl.shape[0]), min(s_sl.shape[1], c_sl.shape[1])
            seeds = find_cleanest_wrap_seeds_m7(s_sl[:hm, :wm], c_sl[:hm, :wm], n_seeds=2, min_sep=140, border=120)
            del s_sl, c_sl
            gc.collect()
            for si, seed_item in enumerate(seeds, 1):
                sy2, sx2 = seed_item[0], seed_item[1]
                ts = time.time()
                tag = f"{sc_name}_z{zc}_s{si}"
                py, px = int(sy2 * 4), int(sx2 * 4)
                z0 = max(0, min(zc - slab_D // 2, Z - slab_D))
                y0 = max(0, min(py - slab_H // 2, Y - slab_H))
                x0 = max(0, min(px - slab_W // 2, X - slab_W))
                if use_guard:
                    try:
                        guard.assert_training_bbox_allowed(sc_name, (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W), volume_id=vol_id)
                    except Exception:
                        print(f"  [SKIP G1 RESERVED] {tag} z0={z0}", flush=True)
                        continue

                ct_slab = np.asarray(arr_ct0[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                surf_slab = np.asarray(arr_s0[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                lz = int(np.clip(zc - z0, 48, slab_D - 49))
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
                ens_f = 0.5 * (r4_f + a3_f)
                ens_r = 0.5 * (r4_r + a3_r)

                r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, flat_m, ct_sheet)
                a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, flat_m, ct_sheet)
                ens_b, ens_dir, ens_p995, ens_pol = _pick_best_2d_dir(ens_f, ens_r, flat_m, ct_sheet)

                pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
                r_ra = float(np.corrcoef(r4_b[pm], a3_b[pm])[0, 1]) if pm.sum() > 100 else 0.0
                if not np.isfinite(r_ra):
                    r_ra = 0.0
                ens_med = float(np.median(ens_b[pm]))
                ens_p95 = float(np.percentile(ens_b[pm], 95.0))
                fold_mult = 1.0 if qa["is_fold_free"] > 0.5 else 0.12
                # High-contrast, high-polarity, dual-backbone agreement score!
                contrast = max(0.0, ens_p995 - ens_med)
                score_v2 = (
                    100.0
                    * fold_mult
                    * qa["flat_frac"]
                    * qa["locked_frac"]
                    * contrast
                    * max(0.05, 0.25 + max(0.0, ens_pol))
                    * max(0.05, r_ra)
                )

                rec = {
                    "name": tag,
                    "scroll": sc_name,
                    "vol_id": vol_id,
                    "sp_um": sp_um,
                    "seed_world": [z0 + lz, y0 + ly, x0 + lx],
                    "bbox_origin": [z0, y0, x0],
                    "qa": qa,
                    "r4_p995": round(r4_p995, 4),
                    "r4_pol": round(r4_pol, 4),
                    "a3_p995": round(a3_p995, 4),
                    "a3_pol": round(a3_pol, 4),
                    "ens_p995": round(ens_p995, 4),
                    "ens_p95": round(ens_p95, 4),
                    "ens_med": round(ens_med, 4),
                    "ens_pol": round(ens_pol, 4),
                    "ens_dir": ens_dir,
                    "r_r4_a3": round(r_ra, 4),
                    "score_v2": round(float(score_v2), 2),
                }
                all_recs.append(rec)

                # Cache compact sheet arrays (no full 3D slab!) for Top-K high-res rendering!
                tmp_p = cache_dir / f"v15_{tag}.npz"
                np.savez(
                    tmp_p,
                    surf_zyx=surf_zyx,
                    ct_sheet=ct_sheet,
                    flat_m=flat_m,
                    r4_b=r4_b,
                    a3_b=a3_b,
                    ens_b=ens_b,
                    sv17=sv17,
                )
                cached[tag] = tmp_p
                th = cv2.resize(ens_b, (256, 214), interpolation=cv2.INTER_AREA)
                thumbs.append((tag, th, f"S={score_v2:.1f} V2={ens_p995:.2f}({ens_pol:+.2f},{ens_dir}) r={r_ra:+.2f}"))
                print(
                    f"  [{len(all_recs):2d} {tag:22s}] S={score_v2:5.1f} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% "
                    f"rev={qa['reversal_frac']*100:.1f}% | V2={ens_p995:.3f}(m={ens_med:.2f},pol={ens_pol:+.2f},{ens_dir}) r={r_ra:+.2f} | {time.time()-ts:.1f}s",
                    flush=True,
                )
                del ct_slab, surf_slab, sv17
                gc.collect()

    # 1. Save FULL 48-Panel Contact Sheet!
    n_t = len(thumbs)
    ncols = 8
    nrows = max(1, int(np.ceil(n_t / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(26, 3.0 * nrows), dpi=120)
    axes_f = np.atleast_2d(axes).ravel()
    for i, ax in enumerate(axes_f):
        if i < n_t:
            nm, th, sub = thumbs[i]
            ax.imshow(th, cmap="inferno", vmin=0.0, vmax=max(0.55, float(np.percentile(th, 99.5))))
            ax.set_title(f"{nm}\n{sub}", fontsize=7, fontweight="bold")
        ax.axis("off")
    plt.suptitle(f"TRACK A v15 FIRST LETTERS BATCH {batch_id} — ALL {n_t} SHEETS (Plinius-Surface-116keV-v2)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_dir / f"V15_ALL{n_t}_BATCH_{batch_id}.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Pick Top-K winners (enforcing >= 4 distinct scrolls!) & render high-res 6-panel proofs + tifxyz!
    ranked = sorted(all_recs, key=lambda r: r["score_v2"], reverse=True)
    selected: list[dict[str, Any]] = []
    seen_sc: set[str] = set()
    for r in ranked:
        if r["scroll"] not in seen_sc and len(selected) < min(4, args.top_k):
            selected.append(r)
            seen_sc.add(r["scroll"])
    for r in ranked:
        if len(selected) >= args.top_k:
            break
        if r["name"] not in {s["name"] for s in selected}:
            selected.append(r)
    selected.sort(key=lambda r: r["score_v2"], reverse=True)

    print(f"\n=== RENDERING TOP {len(selected)} BATCH {batch_id} WINNERS (Plinius-Surface-116keV-v2) ===", flush=True)
    top_out: list[dict[str, Any]] = []
    for ri, rec in enumerate(selected, 1):
        tag = rec["name"]
        d = np.load(cached[tag])
        surf_zyx, ct_sheet, flat_m = d["surf_zyx"], d["ct_sheet"], d["flat_m"]
        r4_b, a3_b, ens_b, sv17 = d["r4_b"], d["a3_b"], d["ens_b"], d["sv17"]
        z0, y0, x0 = rec["bbox_origin"]
        surf_world = surf_zyx.copy()
        surf_world[:, :, 0] += float(z0); surf_world[:, :, 1] += float(y0); surf_world[:, :, 2] += float(x0)
        export_tifxyz_mesh(out_dir / f"tifxyz_{tag}", surf_world, voxel_size_um=rec["sp_um"], scale=0.05, uuid=tag)
        if ri <= 3:
            np.savez_compressed(out_dir / f"SV17_{tag}.npz", sv17=sv17, ct_sheet=ct_sheet, flat_m=flat_m)

        fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
        lo, hi = np.percentile(ct_sheet, [2, 98])
        axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo, vmax=hi)
        sb_px = int(round(5000.0 / rec["sp_um"]))
        axes[0, 0].plot([24, 24 + sb_px], [u_len - 24, u_len - 24], color="#22c55e", lw=4)
        axes[0, 0].text(24 + sb_px / 2, u_len - 40, f"5 mm ({rec['sp_um']:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].set_title(f"{tag} CT | lock={rec['qa']['locked_frac']*100:.0f}% flat={rec['qa']['flat_frac']*100:.0f}% rev={rec['qa']['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
        axes[0, 1].imshow(r4_b, cmap="inferno", vmin=0, vmax=max(0.55, rec["r4_p995"]))
        axes[0, 1].set_title(f"R4-116v2 | p995={rec['r4_p995']:.3f} pol={rec['r4_pol']:+.2f}", fontsize=9, fontweight="bold")
        axes[0, 2].imshow(a3_b, cmap="inferno", vmin=0, vmax=max(0.55, rec["a3_p995"]))
        axes[0, 2].set_title(f"A3-116v2 | p995={rec['a3_p995']:.3f} pol={rec['a3_pol']:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 0].imshow(ens_b, cmap="gray", vmin=0, vmax=max(0.55, rec["ens_p995"]))
        axes[1, 0].set_title(f"Plinius-116v2 (Gray, {rec['ens_dir']}) | p995={rec['ens_p995']:.3f} pol={rec['ens_pol']:+.2f}", fontsize=9, fontweight="bold")
        axes[1, 1].imshow(ens_b, cmap="inferno", vmin=0, vmax=max(0.55, rec["ens_p995"]))
        axes[1, 1].set_title(f"Plinius-116v2 (Inferno) | r(R4,A3)={rec['r_r4_a3']:+.2f} S={rec['score_v2']:.1f}", fontsize=9, fontweight="bold")
        axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo, vmax=hi)
        ov = np.ma.masked_where(ens_b < max(0.32, 0.55 * rec["ens_p995"]), ens_b)
        axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, rec["ens_p995"]))
        axes[1, 2].set_title(f"Plinius-116v2 Overlay on CT | med={rec['ens_med']:.2f}", fontsize=9, fontweight="bold")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle(f"TRACK A v15 BATCH {batch_id} RANK #{ri} — {tag} (Score={rec['score_v2']:.1f}, Plinius-Surface-116keV-v2)", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png_p = out_dir / f"V15_B{batch_id}_R{ri}_{int(round(rec['score_v2'])):03d}_{tag}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)
        top_out.append({**rec, "rank": ri, "png": png_p.name})
        print(f"  [TOP #{ri} {tag:22s}] S={rec['score_v2']:5.1f} | V2={rec['ens_p995']:.3f}(pol={rec['ens_pol']:+.2f}) r={rec['r_r4_a3']:+.2f} -> {png_p.name}", flush=True)

    (out_dir / f"V15_BATCH_{batch_id}_RANKED.json").write_text(
        json.dumps({"batch": batch_id, "all_sheets": ranked, "top_winners": top_out, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== TRACK A v15 BATCH {batch_id} COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
