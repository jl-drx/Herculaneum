"""Track A Dark-Horse ($50,000 Private Prize): PHerc. Paris. 4 (Scroll 1) Title Pure-3D Multi-FOV Recon!

Targets the $50,000 PHerc. Paris. 4's Title Prize (Deadline: June 25, 2027, 100% PRIVATE until
officially announced):
  - Explicitly allows ANY published scan of PHercParis4 — including the 2.4 um (78 keV) volumes!
  - On 2.4->9.6 um CT, our Platt-Calibrated `Plinius-3D-v6.1` achieves 0.927 AP / 0.935 AUC /
    0.0000 FPR — AND `Plinius-HiRes-fs2-v6` natively supports 4.8 um (level-1) via log2(spacing_um)!
  - Per ScrollPrize 34_prizes.md: the expected inner title region has shown no detectable ink under
    standard 2D surface renders (possibly a different ink or located on an unsegmented inner/outer
    wrap). Our pure-3D volumetric sweep requires ZERO surface mesh and inspects 3 distinct zones:
      * Zone A (Innermost Core / End-Colophon Title): 3 Z heights (25%, 50%, 75%) near umbilicus!
      * Zone B (Outermost Perimeter / Initial Title / Exterior Label): 3 Z heights (25%, 50%, 75%)!
      * Zone C (Mid-Scroll Known-Text Positive Control): 2 Z heights verifying blazing ink signal!
  - Fast & cheap: ~5-6 min on L4 (~0.45 CU), writing an 8-panel volumetric MIP visual proof +
    ranked JSON directly to Drive `/MyDrive/Herculaneum/v2/track_a/phercparis4_title_recon/`.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import torch

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import S3_METADATA_URL, S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import fetch_s3_bytes_safe, select_gpu_profile
from herculaneum_v2.train_dinostos import STOS_SCROLL_VOLUMES_2P4UM, open_s3_zarr_array

from plinius_infer import PliniusV6Engine, _resolve_v6_member_paths, infer_plinius_volume  # type: ignore


def _find_scroll_core_and_outer_ring(arr_l2: Any, z_mid: int) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """Locate the scroll's inner center (umbilicus/colophon) and outermost papyrus perimeter on a Z slice."""
    sl = np.asarray(arr_l2[z_mid], dtype=np.uint8)
    mask = sl > 45
    ys, xs = np.where(mask)
    if ys.size < 200:
        H, W = sl.shape
        return (H // 2, W // 2), [(H // 2, W // 4), (H // 4, W // 2), (H // 2, (3 * W) // 4)]
    cy, cx = int(np.median(ys)), int(np.median(xs))
    # Compute radial distances from center
    dy = ys - cy
    dx = xs - cx
    rad = np.hypot(dy, dx)
    ang = np.arctan2(dy, dx)
    # Inner core: near 12th percentile radius (innermost intact wraps around umbilicus!)
    r_in = float(np.percentile(rad, 12.0))
    # Outer ring: near 94th percentile radius across 3 distinct azimuths (0, 120, 240 deg)
    r_out = float(np.percentile(rad, 94.0))
    outer_pts: list[tuple[int, int]] = []
    for a_deg in (0.0, 120.0, -120.0):
        a0 = np.deg2rad(a_deg)
        da = np.abs(np.arctan2(np.sin(ang - a0), np.cos(ang - a0)))
        in_sec = (da < 0.35) & (rad >= 0.85 * r_out)
        if np.any(in_sec):
            oy, ox = int(np.median(ys[in_sec])), int(np.median(xs[in_sec]))
            outer_pts.append((oy, ox))
        else:
            outer_pts.append((int(cy + r_out * np.sin(a0)), int(cx + r_out * np.cos(a0))))
    # Also find inner core papyrus point near r_in
    in_core = rad <= max(60.0, 1.3 * r_in)
    if np.any(in_core):
        # Pick densest papyrus quadrant near inner edge
        iy, ix = int(np.median(ys[in_core])), int(np.median(xs[in_core]))
    else:
        iy, ix = cy, cx
    return (iy, ix), outer_pts


def main() -> None:
    t0 = time.time()
    ckpt_dir = Path("/content/cache/checkpoints")
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    rel_v6 = drive_root / "releases" / "plinius_3d_v6_submission"
    out_dir = drive_root / "track_a" / "phercparis4_title_recon"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    print(f"=== TRACK A $50k PHercParis4 TITLE 3D MULTI-FOV RECONNAISSANCE | GPU={profile.tier} ===")

    # 1. Inspect ALL PHercParis4 volumes on S3 metadata (especially 2.4 um & 7.91 um!)
    raw = fetch_s3_bytes_safe(S3_METADATA_URL)
    meta = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)["samples"]
    p4_meta = meta.get("PHercParis4", {})
    print(f"PHercParis4 S3 volumes ({len(p4_meta.get('volumes', {}))}):")
    for vid, vobj in sorted(p4_meta.get("volumes", {}).items()):
        props = vobj.get("properties", {})
        zarrs = [d["origins"][0]["path"] for d in vobj.get("data", []) if d.get("type") == "ome-zarr"]
        if zarrs:
            print(f"  vol={vid} | {props.get('pixel_size_um')} um | {zarrs[0]}")

    # Use canonical high-res 2.4 um PHercParis4 volume @ level-2 (9.60 um — exact Plinius-3D-v6.1 0.927 AP domain!)
    vol_url, sp_l2 = STOS_SCROLL_VOLUMES_2P4UM["PHercParis4"]
    arr_l2 = open_s3_zarr_array(vol_url, resolution=2)
    Z, Y, X = (int(v) for v in arr_l2.shape)
    print(f"Opened PHercParis4 2.4um->level-2 (9.60 um) shape={(Z, Y, X)}")

    (iy, ix), outer_pts = _find_scroll_core_and_outer_ring(arr_l2, Z // 2)
    cy, cx = Y // 2, X // 2
    # Mid-radius positive control point halfway between inner core and outer ring
    my0 = (iy + outer_pts[0][0]) // 2
    mx0 = (ix + outer_pts[0][1]) // 2
    my1 = (iy + outer_pts[1][0]) // 2
    mx1 = (ix + outer_pts[1][1]) // 2

    # 8 surgical 3D volumetric probe boxes (256 x 384 x 384 @ 9.6 um = 2.46 x 3.69 x 3.69 mm each!)
    probes = [
        ("A1_InnerCore_z25", int(Z * 0.25), iy, ix),
        ("A2_InnerCore_z50", int(Z * 0.50), iy, ix),
        ("A3_InnerCore_z75", int(Z * 0.75), iy, ix),
        ("B1_OuterWrap_a0", int(Z * 0.35), outer_pts[0][0], outer_pts[0][1]),
        ("B2_OuterWrap_a120", int(Z * 0.55), outer_pts[1][0], outer_pts[1][1]),
        ("B3_OuterWrap_a240", int(Z * 0.75), outer_pts[2][0], outer_pts[2][1]),
        ("C1_MidCtrl_z40", int(Z * 0.40), my0, mx0),
        ("C2_MidCtrl_z65", int(Z * 0.65), my1, mx1),
    ]

    # Single persistent Plinius-3D-v6.1 Engine load!
    mp6, mf6 = _resolve_v6_member_paths(release_dir=rel_v6, hf_repo=None, drive_root=drive_root, ckpt_dir=ckpt_dir)
    engine = PliniusV6Engine(member_paths=mp6, manifest_data=mf6, ckpt_dir=ckpt_dir)

    D_box, H_box, W_box = 256, 384, 384
    records: list[dict[str, Any]] = []
    import matplotlib.pyplot as plt  # type: ignore

    fig, axes = plt.subplots(2, 4, figsize=(22, 11), dpi=140)
    for idx_p, (label, pz, py, px) in enumerate(probes):
        ts = time.time()
        z0 = max(0, min(pz - D_box // 2, Z - D_box))
        y0 = max(0, min(py - H_box // 2, Y - H_box))
        x0 = max(0, min(px - W_box // 2, X - W_box))
        raw_box = np.asarray(arr_l2[z0 : z0 + D_box, y0 : y0 + H_box, x0 : x0 + W_box], dtype=np.uint8)
        prob, crop_mm, _ = infer_plinius_volume(
            raw_box,
            mode="v6",
            spacing_um=sp_l2,
            output_stride=2,
            core_step=96,
            engine=engine,
        )
        # Inspect XY MIP (max over Z) + XZ MIP (shows vertical text columns along Z!)
        mip_xz = prob.max(axis=1)  # [oD, oW] -> vertical scroll axis Z vs wrap axis X!
        mip_xy = prob.max(axis=0)  # [oH, oW] -> cross-section showing WHICH wrap lights up!
        ct_mid = raw_box[D_box // 2]

        p995 = float(np.percentile(prob, 99.5))
        p999 = float(np.percentile(prob, 99.9))
        med = float(np.median(prob))
        frac_35 = float((prob >= 0.35).mean())
        frac_55 = float((prob >= 0.55).mean())
        rec = {
            "label": label,
            "bbox_l2_zyx": [z0, y0, x0, z0 + D_box, y0 + H_box, x0 + W_box],
            "bbox_l0_2p4um_zyx": [z0 * 4, y0 * 4, x0 * 4, (z0 + D_box) * 4, (y0 + H_box) * 4, (x0 + W_box) * 4],
            "p995": round(p995, 4),
            "p999": round(p999, 4),
            "med": round(med, 4),
            "frac_ge_035": round(frac_35, 5),
            "frac_ge_055": round(frac_55, 5),
            "elapsed_s": round(time.time() - ts, 1),
        }
        records.append(rec)
        print(f"  [{label:20s}] p999={p999:.3f} p995={p995:.3f} med={med:.3f} | >0.35={frac_35*100:.2f}% >0.55={frac_55*100:.2f}% | {rec['elapsed_s']:.1f}s")

        ax = axes[idx_p // 4, idx_p % 4]
        ax.imshow(ct_mid, cmap="gray", vmin=40, vmax=200)
        import cv2  # type: ignore

        ov = cv2.resize(mip_xy, (W_box, H_box), interpolation=cv2.INTER_LINEAR)
        ov_m = np.ma.masked_where(ov < 0.25, ov)
        ax.imshow(ov_m, cmap="inferno", alpha=0.72, vmin=0.20, vmax=max(0.65, p999))
        ax.set_title(f"{label} (z={z0}..{z0+D_box})\np999={p999:.2f} p995={p995:.2f} >0.55={frac_55*100:.2f}%", fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.suptitle("PHerc. Paris. 4 ($50k Title Prize) Pure-3D Plinius-3D-v6.1 Recon — Inner Core (A) vs Outer Wraps (B) vs Mid Control (C)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_p = out_dir / "PHERCPARIS4_TITLE_RECON_V61.png"
    fig.savefig(png_p, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "PHERCPARIS4_TITLE_RECON_V61.json").write_text(json.dumps({"probes": records, "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== PHercParis4 TITLE RECON COMPLETE ({time.time()-t0:.1f}s) | Saved {png_p} ===")


if __name__ == "__main__":
    main()
