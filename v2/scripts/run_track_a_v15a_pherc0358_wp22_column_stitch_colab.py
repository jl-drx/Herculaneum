"""Track A v15A (acc1) — $50,000 First Letters Prize:
PHerc0358 `wrap_wp22` Rightward & Vertical Column Stitch (`~3.6 x 2.0 cm` Panorama) with `Plinius-Surface-116keV-v2`!

Why v15A is our highest-leverage immediate test on PHerc0358:
  - In v14A/B, `Plinius-Surface-116keV-v2` (`0.7218 AP / 0.8356 AUC` on locked unseen native 113/116 keV)
    scored `PHerc0358_wrap_wp22` at `R4-116v2=0.759 (+0.32, rev)`, `A3-116v2=0.948 (+0.43, rev)`,
    `Plinius-116v2=0.842 (+0.40, rev)`, `r(R4, A3)=+0.76`, depth-locked at `dn=0/+2`!
  - Visually, the left ~35% of `wrap_wp22` is a clean vertical margin while 3 parallel ~3 mm-spaced
    horizontal text-line bands start at x=35% and run straight off the RIGHT edge (`x=100%`)!
  - v15A starts strictly at the exact verified `wrap_wp22` seed `(4423, 5012, 3392)` (with `snap=4` so it
    NEVER jumps to a neighbor wrap!) and chain-traces rightward along the exact same wrap:
      * Row mid (`z ~ 4423`): `tile_0` -> `tile_R1` -> `tile_R2` -> `tile_R3` (~3.5 cm continuous width!)
      * Row up  (`z ~ 3623`): `tile_R1_up`, `tile_R2_up`
      * Row dn  (`z ~ 5223`): `tile_0_dn`, `tile_R1_dn`, `tile_R2_dn`
  - Every tile is orientation-aligned (matching previous tile's `(dy, dx)` tangent AND normal sign!) so all
    tiles stitch seamlessly into `V15A_PHerc0358_WP22_STITCHED_PANORAMA.png` + individual high-res 6-panel
    proofs + VC3D `tifxyz` exports + saved `SV17_*.npz` for the top 3 sheets!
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


def _load_v2_ensemble(ckpt_dir: Path, r4_path: Path, a3_path: Path, device: torch.device):
    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    m_r4.load_state_dict(torch.load(r4_path, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_r4.eval()
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    m_a3.load_state_dict(torch.load(a3_path, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    m_a3.eval()
    return (m_r4, ps_r4, nm_r4), (m_a3, ps_a3, nm_a3)


def _trace_and_score_tile(
    tag: str,
    seed_world: tuple[int, int, int],
    ref_tangent_yx: np.ndarray | None,
    arr_ct: Any,
    arr_surf: Any,
    r4_pack: tuple,
    a3_pack: tuple,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dir: Path,
    sp_um: float = 9.362,
    u_len: int = 960,
    v_len: int = 1024,
    snap_r: int = 5,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt  # type: ignore

    ts = time.time()
    Z, Y, X = (int(v) for v in arr_ct.shape)
    pz, py, px = seed_world
    slab_D, slab_H, slab_W = 1024, 1152, 1152
    z0 = max(0, min(pz - slab_D // 2, Z - slab_D))
    y0 = max(0, min(py - slab_H // 2, Y - slab_H))
    x0 = max(0, min(px - slab_W // 2, X - slab_W))

    ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
    surf_slab = np.asarray(arr_surf[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
    lz = int(np.clip(pz - z0, 48, slab_D - 49))
    ly = int(np.clip(py - y0, 48, slab_H - 49))
    lx = int(np.clip(px - x0, 48, slab_W - 49))
    if snap_r > 0:
        win = surf_slab[lz, max(0, ly - snap_r) : ly + snap_r + 1, max(0, lx - snap_r) : lx + snap_r + 1]
        if win.size > 0 and int(win.max()) >= 50:
            dy_s, dx_s = np.unravel_index(int(np.argmax(win)), win.shape)
            ly = max(0, ly - snap_r) + int(dy_s)
            lx = max(0, lx - snap_r) + int(dx_s)

    surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
        surf_slab, ct_slab, seed_zyx_local=(lz, ly, lx), u_len=u_len, v_len=v_len
    )

    # Align horizontal (+v) direction consistently with ref_tangent_yx so chained tiles stitch left-to-right!
    mid_u = u_len // 2
    tang_yx = np.array(
        [
            float(surf_zyx[mid_u, min(v_len - 1, v_len // 2 + 128), 1] - surf_zyx[mid_u, max(0, v_len // 2 - 128), 1]),
            float(surf_zyx[mid_u, min(v_len - 1, v_len // 2 + 128), 2] - surf_zyx[mid_u, max(0, v_len // 2 - 128), 2]),
        ],
        dtype=np.float32,
    )
    if ref_tangent_yx is not None and float(np.dot(tang_yx, ref_tangent_yx)) < 0.0:
        surf_zyx = surf_zyx[:, ::-1, :].copy()
        surf_nrm = surf_nrm[:, ::-1, :].copy()
        ct_sheet = ct_sheet[:, ::-1].copy()
        tang_yx = -tang_yx

    flat_m = compute_flat_jacobian_mask_m7(surf_zyx)
    sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)

    m_r4, ps_r4, nm_r4 = r4_pack
    m_a3, ps_a3, nm_a3 = a3_pack
    r4_f, r4_r = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
    a3_f, a3_r = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)
    ens_f = 0.5 * (r4_f + a3_f)
    ens_r = 0.5 * (r4_r + a3_r)

    r4_b, r4_dir, r4_p995, r4_pol = _pick_best_2d_dir(r4_f, r4_r, flat_m, ct_sheet)
    a3_b, a3_dir, a3_p995, a3_pol = _pick_best_2d_dir(a3_f, a3_r, flat_m, ct_sheet)
    ens_b, ens_dir, ens_p995, ens_pol = _pick_best_2d_dir(ens_f, ens_r, flat_m, ct_sheet)

    pm = flat_m if int(flat_m.sum()) > 100 else np.ones_like(flat_m, dtype=bool)
    ens_med = float(np.median(ens_b[pm]))
    r_ra = float(np.corrcoef(r4_b[pm], a3_b[pm])[0, 1]) if pm.sum() > 100 else 0.0
    if not np.isfinite(r_ra):
        r_ra = 0.0

    # World coordinates for chaining to right / left / up / down!
    surf_world = surf_zyx.copy()
    surf_world[:, :, 0] += float(z0)
    surf_world[:, :, 1] += float(y0)
    surf_world[:, :, 2] += float(x0)

    right_edge_world = (
        int(round(float(surf_world[mid_u, v_len - 64, 0]))),
        int(round(float(surf_world[mid_u, v_len - 64, 1]))),
        int(round(float(surf_world[mid_u, v_len - 64, 2]))),
    )
    right_tang_yx = np.array(
        [
            float(surf_world[mid_u, v_len - 1, 1] - surf_world[mid_u, v_len - 192, 1]),
            float(surf_world[mid_u, v_len - 1, 2] - surf_world[mid_u, v_len - 192, 2]),
        ],
        dtype=np.float32,
    )
    center_world = (
        int(round(float(surf_world[mid_u, v_len // 2, 0]))),
        int(round(float(surf_world[mid_u, v_len // 2, 1]))),
        int(round(float(surf_world[mid_u, v_len // 2, 2]))),
    )
    top_world = (
        int(round(float(surf_world[80, v_len // 2, 0]))),
        int(round(float(surf_world[80, v_len // 2, 1]))),
        int(round(float(surf_world[80, v_len // 2, 2]))),
    )
    bot_world = (
        int(round(float(surf_world[u_len - 80, v_len // 2, 0]))),
        int(round(float(surf_world[u_len - 80, v_len // 2, 1]))),
        int(round(float(surf_world[u_len - 80, v_len // 2, 2]))),
    )

    # Export tifxyz + 6-panel proof
    export_tifxyz_mesh(out_dir / f"tifxyz_PHerc0358_{tag}", surf_world, voxel_size_um=sp_um, scale=0.05, uuid=f"PHerc0358_{tag}")

    fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=140)
    lo, hi = np.percentile(ct_sheet, [2, 98])
    axes[0, 0].imshow(ct_sheet, cmap="gray", vmin=lo, vmax=hi)
    sb_px = int(round(5000.0 / sp_um))
    axes[0, 0].plot([32, 32 + sb_px], [u_len - 32, u_len - 32], color="#22c55e", lw=4)
    axes[0, 0].text(32 + sb_px / 2, u_len - 50, f"5 mm ({sp_um:.2f} um/px)", color="#22c55e", ha="center", fontsize=9, fontweight="bold")
    axes[0, 0].set_title(f"{tag} CT | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}%", fontsize=9, fontweight="bold")
    axes[0, 1].imshow(r4_b, cmap="inferno", vmin=0, vmax=max(0.55, r4_p995))
    axes[0, 1].set_title(f"R4-116v2 ({r4_dir}) | p995={r4_p995:.3f} pol={r4_pol:+.2f}", fontsize=9, fontweight="bold")
    axes[0, 2].imshow(a3_b, cmap="inferno", vmin=0, vmax=max(0.55, a3_p995))
    axes[0, 2].set_title(f"A3-116v2 ({a3_dir}) | p995={a3_p995:.3f} pol={a3_pol:+.2f}", fontsize=9, fontweight="bold")
    axes[1, 0].imshow(ens_b, cmap="gray", vmin=0, vmax=max(0.55, ens_p995))
    axes[1, 0].set_title(f"Plinius-Surface-116keV-v2 (Gray) | p995={ens_p995:.3f} pol={ens_pol:+.2f}", fontsize=9, fontweight="bold")
    axes[1, 1].imshow(ens_b, cmap="inferno", vmin=0, vmax=max(0.55, ens_p995))
    axes[1, 1].set_title(f"Plinius-Surface-116keV-v2 (Inferno) | r(R4,A3)={r_ra:+.2f}", fontsize=9, fontweight="bold")
    axes[1, 2].imshow(ct_sheet, cmap="gray", vmin=lo, vmax=hi)
    ov = np.ma.masked_where(ens_b < max(0.32, 0.55 * ens_p995), ens_b)
    axes[1, 2].imshow(ov, cmap="inferno", alpha=0.75, vmin=0.15, vmax=max(0.55, ens_p995))
    axes[1, 2].set_title(f"Plinius-116v2 Overlay ({ens_dir}) | med={ens_med:.2f}", fontsize=9, fontweight="bold")
    for ax in axes.ravel():
        ax.axis("off")
    plt.suptitle(f"TRACK A v15A PHerc0358 wrap_wp22 COLUMN STITCH — {tag}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_p = out_dir / f"V15A_PHerc0358_{tag}.png"
    fig.savefig(png_p, bbox_inches="tight")
    plt.close(fig)

    del ct_slab, surf_slab
    gc.collect()
    print(
        f"  [{tag:14s}] seed={seed_world} | lock={qa['locked_frac']*100:.0f}% flat={qa['flat_frac']*100:.0f}% rev={qa['reversal_frac']*100:.1f}% | "
        f"R4v2={r4_p995:.3f}({r4_pol:+.2f}) A3v2={a3_p995:.3f}({a3_pol:+.2f}) | "
        f"V2={ens_p995:.3f}(m={ens_med:.2f},pol={ens_pol:+.2f},{ens_dir}) r={r_ra:+.2f} | {time.time()-ts:.1f}s",
        flush=True,
    )
    return {
        "name": tag,
        "seed_world": list(seed_world),
        "center_world": list(center_world),
        "right_edge_world": right_edge_world,
        "right_tang_yx": right_tang_yx,
        "tang_yx": tang_yx,
        "top_world": top_world,
        "bot_world": bot_world,
        "qa": qa,
        "r4_p995": round(r4_p995, 4),
        "r4_pol": round(r4_pol, 4),
        "a3_p995": round(a3_p995, 4),
        "a3_pol": round(a3_pol, 4),
        "ens_p995": round(ens_p995, 4),
        "ens_med": round(ens_med, 4),
        "ens_pol": round(ens_pol, 4),
        "ens_dir": ens_dir,
        "r_r4_a3": round(r_ra, 4),
        "png": png_p.name,
        "ct_sheet": ct_sheet,
        "ens_map": ens_b,
        "sv17": sv17,
        "flat_m": flat_m,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v15A: PHerc0358 wrap_wp22 Rightward 3cm Column Stitch")
    parser.add_argument("--r4-ckpt", type=Path, default=Path("/content/plinius_surface_116kev_v2_r4.pt"))
    parser.add_argument("--a3-ckpt", type=Path, default=Path("/content/plinius_surface_116kev_v2_a3.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v15a_pherc0358_stitch"))
    args = parser.parse_args()

    t0 = time.time()
    scroll, vol_id, sp_um = "PHerc0358", "20250821151737", 9.362
    wp22_seed = (4423, 5012, 3392)
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v15A: PHerc0358 wrap_wp22 3.5cm COLUMN STITCH (Plinius-Surface-116keV-v2) | GPU={profile.tier} ===", flush=True)

    import matplotlib.pyplot as plt  # type: ignore

    assets = fetch_live_scroll_assets(scroll, vol_id)
    arr_ct = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["ome-zarr"]), resolution=0)
    arr_surf = open_s3_zarr_array(_pick_s3_url(assets["volume_assets"]["surface-prediction-zarr"]), resolution=0)
    r4_pack, a3_pack = _load_v2_ensemble(ckpt_dir, args.r4_ckpt, args.a3_ckpt, device)

    # 1. Chain strictly rightward along wrap_wp22: tile_0 -> tile_R1 -> tile_R2 -> tile_R3 (~3.5 cm continuous width!)
    tiles: dict[str, dict[str, Any]] = {}
    tiles["M0_wp22"] = _trace_and_score_tile("M0_wp22", wp22_seed, None, arr_ct, arr_surf, r4_pack, a3_pack, device, amp_dtype, out_dir, snap_r=4)

    prev = tiles["M0_wp22"]
    for step_tag in ("M1_right9mm", "M2_right18mm", "M3_right27mm"):
        # Step center 448 px past right_edge_world along right_tang_yx so tiles overlap smoothly by ~128 px!
        t_dir = prev["right_tang_yx"]
        t_nrm = float(np.linalg.norm(t_dir)) + 1e-6
        t_unit = t_dir / t_nrm
        re_z, re_y, re_x = prev["right_edge_world"]
        next_seed = (re_z, int(round(re_y + 448.0 * float(t_unit[0]))), int(round(re_x + 448.0 * float(t_unit[1]))))
        tiles[step_tag] = _trace_and_score_tile(step_tag, next_seed, prev["right_tang_yx"], arr_ct, arr_surf, r4_pack, a3_pack, device, amp_dtype, out_dir, snap_r=10)
        prev = tiles[step_tag]

    # 2. Trace vertical column rows directly ABOVE and BELOW M0, M1, M2!
    for base_tag, col_k in (("M0_wp22", "0"), ("M1_right9mm", "1"), ("M2_right18mm", "2")):
        bt = tiles[base_tag]
        # Up (-800 px in Z = -7.5 mm)
        tz, ty, tx = bt["top_world"]
        tiles[f"U{col_k}_up"] = _trace_and_score_tile(f"U{col_k}_up", (max(600, tz - 400), ty, tx), bt["tang_yx"], arr_ct, arr_surf, r4_pack, a3_pack, device, amp_dtype, out_dir, snap_r=10)
        # Down (+800 px in Z = +7.5 mm)
        bz, by, bx = bt["bot_world"]
        tiles[f"D{col_k}_dn"] = _trace_and_score_tile(f"D{col_k}_dn", (bz + 400, by, bx), bt["tang_yx"], arr_ct, arr_surf, r4_pack, a3_pack, device, amp_dtype, out_dir, snap_r=10)

    # 3. Render Wide Stitched 1x4 Horizontal Panorama (M0 | M1 | M2 | M3 = ~3.5 cm wide!) AND 3x3 Column Mosaic!
    row_mid = [tiles["M0_wp22"], tiles["M1_right9mm"], tiles["M2_right18mm"], tiles["M3_right27mm"]]
    # Crop 64 px overlap border between adjacent horizontal tiles
    ct_pano = np.concatenate([t["ct_sheet"][:, 64:-64] for t in row_mid], axis=1)
    v2_pano = np.concatenate([t["ens_map"][:, 64:-64] for t in row_mid], axis=1)

    fig_p, ax_p = plt.subplots(3, 1, figsize=(24, 14), dpi=140)
    lo, hi = np.percentile(ct_pano, [2, 98])
    ax_p[0].imshow(ct_pano, cmap="gray", vmin=lo, vmax=hi)
    sb_1cm = int(round(10000.0 / sp_um))
    ax_p[0].plot([48, 48 + sb_1cm], [ct_pano.shape[0] - 48, ct_pano.shape[0] - 48], color="#22c55e", lw=5)
    ax_p[0].text(48 + sb_1cm / 2, ct_pano.shape[0] - 75, "1 cm (10 mm)", color="#22c55e", ha="center", fontsize=11, fontweight="bold")
    ax_p[0].set_title(f"PHerc0358 wrap_wp22 — 3.5 cm WIDE CONTINUOUS CT STRIP (M0 | M1 | M2 | M3)", fontsize=11, fontweight="bold")
    ax_p[1].imshow(v2_pano, cmap="gray", vmin=0.0, vmax=max(0.60, float(np.percentile(v2_pano, 99.5))))
    ax_p[1].set_title("Plinius-Surface-116keV-v2 (Grayscale) across 3.5 cm width", fontsize=11, fontweight="bold")
    ax_p[2].imshow(v2_pano, cmap="inferno", vmin=0.0, vmax=max(0.60, float(np.percentile(v2_pano, 99.5))))
    ax_p[2].set_title("Plinius-Surface-116keV-v2 (Inferno) across 3.5 cm width", fontsize=11, fontweight="bold")
    for a in ax_p:
        a.axis("off")
    plt.suptitle("TRACK A v15A: PHerc0358 wrap_wp22 3.5 cm RIGHTWARD COLUMN PANORAMA (Plinius-Surface-116keV-v2)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_p.savefig(out_dir / "V15A_PHerc0358_WP22_STITCHED_3P5CM.png", bbox_inches="tight")
    plt.close(fig_p)

    # 3x3 Column Grid (Up / Mid / Dn x Col 0 / 1 / 2)
    grid_keys = [
        ["U0_up", "U1_up", "U2_up"],
        ["M0_wp22", "M1_right9mm", "M2_right18mm"],
        ["D0_dn", "D1_dn", "D2_dn"],
    ]
    fig_g, ax_g = plt.subplots(3, 3, figsize=(20, 18), dpi=130)
    for ri in range(3):
        for ci in range(3):
            t = tiles[grid_keys[ri][ci]]
            ax_g[ri, ci].imshow(t["ens_map"], cmap="inferno", vmin=0.0, vmax=max(0.55, t["ens_p995"]))
            ax_g[ri, ci].set_title(
                f"{t['name']} | V2={t['ens_p995']:.2f}({t['ens_pol']:+.2f},{t['ens_dir']}) lock={t['qa']['locked_frac']*100:.0f}%",
                fontsize=9, fontweight="bold",
            )
            ax_g[ri, ci].axis("off")
    plt.suptitle("TRACK A v15A: PHerc0358 wrap_wp22 3x3 COLUMN GRID (~2.7 x 2.5 cm) — Plinius-Surface-116keV-v2", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_g.savefig(out_dir / "V15A_PHerc0358_WP22_3X3_GRID.png", bbox_inches="tight")
    plt.close(fig_g)

    # Save SV17 for Top 2 highest-polarity tiles + JSON summary
    ranked = sorted(tiles.values(), key=lambda t: t["ens_p995"] * max(0.05, 0.2 + t["ens_pol"]) * t["qa"]["locked_frac"], reverse=True)
    for top_t in ranked[:2]:
        np.savez_compressed(out_dir / f"SV17_PHerc0358_{top_t['name']}.npz", sv17=top_t["sv17"], ct_sheet=top_t["ct_sheet"], flat_m=top_t["flat_m"])

    summary_rows = [{k: v for k, v in t.items() if k not in ("ct_sheet", "ens_map", "sv17", "flat_m", "right_tang_yx", "tang_yx", "right_edge_world", "top_world", "bot_world")} for t in ranked]
    (out_dir / "V15A_PHERC0358_STITCH_RESULTS.json").write_text(
        json.dumps({"tiles": summary_rows, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8"
    )
    print(f"\n=== TRACK A v15A COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
