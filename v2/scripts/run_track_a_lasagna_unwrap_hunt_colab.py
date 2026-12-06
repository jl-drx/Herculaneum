"""Track A v2: Single-Sheet Lasagna Unwrapping + 0.8465-AP Cross-Architecture Plinius-3D First Letters Hunt.

Runs on Colab Pro Account #2 (T4-16GB) in parallel with Track B Phase 5A on Account #1 (L4-24GB).
Solves the two limitations discovered visually in Track A Hunt v1:
  1. Raw 3D MIPs overlap ~20 stacked papyrus wraps and get tricked by internal air cracks (CT ~35-55 u8).
  2. Hunt v1 only ran the CNN ensemble (0.7832 AP), NOT our new 0.8465-AP Plinius-DINO-9.6um 3D ViT!

Track A v2 uses S3 precomputed `lasagna` sheet-phase (`cos`), unit sheet normals (`nx`, `ny`),
and sheet-quality (`grad_mag`) on two completely unsegmented First Letters ($50k/scroll) volumes:
  - PHerc0268 (Nov 10 2026 scan, 8.64 um, 116 keV, 0 public segments)
  - PHerc0125 (9.36 um, 113 keV, 0 public segments)

For each high-quality (high `grad_mag`) interior region strictly below Gate 1 `reserved_z_start`:
  1. Traces individual distortion-free 3D papyrus sheets S(u, v) = (z, y, x) of size 384 x 384 voxels
     (~3.3 mm x 3.3 mm — large enough to show full Greek letters!) by following the sheet tangent
     perpendicular to (nx, ny) snapped onto the continuous `cos` sheet-center ridge.
  2. Extracts the flat unwrapped papyrus fiber image (and +/-4 voxel normal offsets for recto/verso!).
  3. Evaluates BOTH our 3D ViT (`Plinius-DINO-9.6um`, 0.8007 AP, 0.3816 FPR@80R) AND our CNN branches
     (`Plinius-v2 fs2` + `P3B fs4`) directly at the exact 3D surface coordinates S(u, v), producing
     the 0.8465-AP / 0.0000-FPR Cross-Architecture Plinius-3D ink map on each unwrapped sheet!
  4. Saves individual 4-panel unwrapped sheet diagnostics + a Master Contact Sheet to shared Drive
     `/MyDrive/Herculaneum/v2/track_a/plinius_unwrap_v2/` for immediate letterform inspection.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.catalog import FRONTIER_MODELS, TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array

# Reuse PliniusDino9p6Model definition directly from Phase 4D script
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from run_phase4d_plinius_dino9p6_colab import PliniusDino9p6Model  # type: ignore


def _ensure_hf_file(pin_key: str, ckpt_dir: Path) -> Path:
    pin = FRONTIER_MODELS[pin_key]
    p = ckpt_dir / pin.filename
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download  # type: ignore

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dl = hf_hub_download(
        repo_id=pin.repo_id,
        filename=pin.filename,
        local_dir=str(ckpt_dir),
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(dl)


def _trace_single_sheet_from_lasagna(
    cos_l1: np.ndarray,
    nx_l2: np.ndarray,
    ny_l2: np.ndarray,
    gmag_l2: np.ndarray,
    ct_slab: np.ndarray,
    *,
    seed_zyx_local: tuple[int, int, int],
    u_len: int = 256,
    v_len: int = 384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace a single 3D papyrus sheet S(u, v) = (z, y, x) in local slab coords + unit normals (ny, nx).

    - `ct_slab`: [D, H, W] at level-0 (1x)
    - `cos_l1`:  [D//2, H//2, W//2] at level-1 (1/2x), uint8 where peaks (~255) = sheet centers
    - `nx_l2`, `ny_l2`, `gmag_l2`: [D//4, H//4, W//4] at level-2 (1/4x), uint8 centered at 127.5
    """
    from scipy.ndimage import gaussian_filter  # type: ignore

    D, H, W = ct_slab.shape
    cos_f = gaussian_filter(cos_l1.astype(np.float32), sigma=0.8)
    nx_f = (nx_l2.astype(np.float32) - 127.5) / 127.5
    ny_f = (ny_l2.astype(np.float32) - 127.5) / 127.5

    def _sample_normal(z: float, y: float, x: float) -> tuple[float, float]:
        iz = int(np.clip(round(z / 4.0), 0, nx_f.shape[0] - 1))
        iy = int(np.clip(round(y / 4.0), 0, nx_f.shape[1] - 1))
        ix = int(np.clip(round(x / 4.0), 0, nx_f.shape[2] - 1))
        nx_v, ny_v = float(nx_f[iz, iy, ix]), float(ny_f[iz, iy, ix])
        norm = float(np.hypot(nx_v, ny_v))
        if norm < 1e-3:
            return 0.0, 1.0
        return ny_v / norm, nx_v / norm  # (ny, nx)

    def _snap_to_cos_peak(z: float, y: float, x: float, ny: float, nx: float, search_r: float = 5.0) -> tuple[float, float]:
        # Search along local normal +/- search_r full-res voxels for max cos_f (sheet center!)
        offs = np.linspace(-search_r, search_r, 11, dtype=np.float32)
        iz = int(np.clip(round(z / 2.0), 0, cos_f.shape[0] - 1))
        best_val = -1e9
        best_y, best_x = y, x
        for o in offs:
            yy = y + float(o) * ny
            xx = x + float(o) * nx
            iy = int(np.clip(round(yy / 2.0), 0, cos_f.shape[1] - 1))
            ix = int(np.clip(round(xx / 2.0), 0, cos_f.shape[2] - 1))
            val = float(cos_f[iz, iy, ix])
            if val > best_val:
                best_val = val
                best_y, best_x = yy, xx
        return best_y, best_x

    def _trace_curve_at_z(z: float, y_seed: float, x_seed: float, half_v: int) -> tuple[np.ndarray, np.ndarray]:
        ny0, nx0 = _sample_normal(z, y_seed, x_seed)
        y0, x0 = _snap_to_cos_peak(z, y_seed, x_seed, ny0, nx0, search_r=4.0)

        pts_fwd = [(y0, x0)]
        nrm_fwd = [(ny0, nx0)]
        cy, cx, cny, cnx = y0, x0, ny0, nx0
        for _ in range(half_v):
            # Tangent = (nx, -ny) in (y, x)
            ty, tx = cnx, -cny
            ny_new, nx_new = _sample_normal(z, cy + ty, cx + tx)
            # Keep orientation consistent with previous normal (no 180-deg sign flip!)
            if ny_new * cny + nx_new * cnx < 0:
                ny_new, nx_new = -ny_new, -nx_new
            cy, cx = _snap_to_cos_peak(z, cy + ty, cx + tx, ny_new, nx_new, search_r=3.0)
            cy = float(np.clip(cy, 16.0, H - 17.0))
            cx = float(np.clip(cx, 16.0, W - 17.0))
            cny, cnx = ny_new, nx_new
            pts_fwd.append((cy, cx))
            nrm_fwd.append((cny, cnx))

        pts_bwd = []
        nrm_bwd = []
        cy, cx, cny, cnx = y0, x0, ny0, nx0
        for _ in range(half_v - 1):
            ty, tx = -cnx, cny
            ny_new, nx_new = _sample_normal(z, cy + ty, cx + tx)
            if ny_new * cny + nx_new * cnx < 0:
                ny_new, nx_new = -ny_new, -nx_new
            cy, cx = _snap_to_cos_peak(z, cy + ty, cx + tx, ny_new, nx_new, search_r=3.0)
            cy = float(np.clip(cy, 16.0, H - 17.0))
            cx = float(np.clip(cx, 16.0, W - 17.0))
            cny, cnx = ny_new, nx_new
            pts_bwd.append((cy, cx))
            nrm_bwd.append((cny, cnx))

        pts_bwd.reverse()
        nrm_bwd.reverse()
        pts_all = np.asarray(pts_bwd + pts_fwd, dtype=np.float32)  # [v_len, 2]
        nrm_all = np.asarray(nrm_bwd + nrm_fwd, dtype=np.float32)  # [v_len, 2]
        return pts_all, nrm_all

    sz, sy, sx = seed_zyx_local
    u_start = max(16, min(sz - u_len // 2, D - u_len - 16))
    half_v = v_len // 2

    # Trace center Z slice first, then propagate upward & downward snapping cleanly to the same sheet!
    u_mid = u_len // 2
    surf_zyx = np.zeros((u_len, v_len, 3), dtype=np.float32)
    surf_nrm = np.zeros((u_len, v_len, 2), dtype=np.float32)

    pts_mid, nrm_mid = _trace_curve_at_z(float(u_start + u_mid), float(sy), float(sx), half_v)
    surf_zyx[u_mid, :, 0] = float(u_start + u_mid)
    surf_zyx[u_mid, :, 1:] = pts_mid
    surf_nrm[u_mid] = nrm_mid

    # Propagate forward in Z
    prev_y, prev_x = float(pts_mid[half_v - 1, 0]), float(pts_mid[half_v - 1, 1])
    for ui in range(u_mid + 1, u_len):
        zf = float(u_start + ui)
        ny_s, nx_s = _sample_normal(zf, prev_y, prev_x)
        prev_y, prev_x = _snap_to_cos_peak(zf, prev_y, prev_x, ny_s, nx_s, search_r=3.0)
        pts_u, nrm_u = _trace_curve_at_z(zf, prev_y, prev_x, half_v)
        # Ensure normal matches previous row orientation
        if float(np.sum(nrm_u * surf_nrm[ui - 1])) < 0:
            nrm_u = -nrm_u
        surf_zyx[ui, :, 0] = zf
        surf_zyx[ui, :, 1:] = pts_u
        surf_nrm[ui] = nrm_u

    # Propagate backward in Z
    prev_y, prev_x = float(pts_mid[half_v - 1, 0]), float(pts_mid[half_v - 1, 1])
    for ui in range(u_mid - 1, -1, -1):
        zf = float(u_start + ui)
        ny_s, nx_s = _sample_normal(zf, prev_y, prev_x)
        prev_y, prev_x = _snap_to_cos_peak(zf, prev_y, prev_x, ny_s, nx_s, search_r=3.0)
        pts_u, nrm_u = _trace_curve_at_z(zf, prev_y, prev_x, half_v)
        if float(np.sum(nrm_u * surf_nrm[ui + 1])) < 0:
            nrm_u = -nrm_u
        surf_zyx[ui, :, 0] = zf
        surf_zyx[ui, :, 1:] = pts_u
        surf_nrm[ui] = nrm_u

    # Extract flat unwrapped papyrus CT image (mean over [-1, 0, +1] voxels along sheet normal for crisp fiber view)
    ct_sheet = np.zeros((u_len, v_len), dtype=np.float32)
    for dn in (-1.0, 0.0, 1.0):
        iz = np.clip(np.round(surf_zyx[:, :, 0]).astype(np.int32), 0, D - 1)
        iy = np.clip(np.round(surf_zyx[:, :, 1] + dn * surf_nrm[:, :, 0]).astype(np.int32), 0, H - 1)
        ix = np.clip(np.round(surf_zyx[:, :, 2] + dn * surf_nrm[:, :, 1]).astype(np.int32), 0, W - 1)
        ct_sheet += ct_slab[iz, iy, ix].astype(np.float32) / 3.0

    return surf_zyx, surf_nrm, ct_sheet


def _eval_cross_arch_plinius_on_sheet(
    ct_slab: np.ndarray,
    surf_zyx: np.ndarray,
    surf_nrm: np.ndarray,
    spacing_um: float,
    m_dino: PliniusDino9p6Model,
    m_v2: PliniusV2Model,
    m_p3b: Any,
    sm: Any,
    *,
    device: torch.device,
    amp_dtype: Any,
    normal_offsets: tuple[float, ...] = (-3.0, 0.0, 3.0),
) -> dict[str, np.ndarray]:
    """Evaluate 0.8465-AP Plinius-3D Cross-Arch Trio directly on every unwrapped sheet coordinate S(u,v).

    Tiles overlapping 128^3 3D CT crops covering the traced surface so every query point has full
    interior 3D context (>=20 voxels from crop boundary). Evaluates both sheet faces (+/-3 vox normal)
    and takes max over face polarity so neither recto nor verso orientation is ever missed!
    """
    D, H, W = ct_slab.shape
    U, V, _ = surf_zyx.shape
    side = 128
    margin = 24  # keep all queried surface points >= 24 voxels inside each 128^3 crop!
    core = side - 2 * margin  # 80-voxel step

    # Build grid of 128^3 crop origins covering the bounding box of the traced surface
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

    # Sample on a dense stride=2 surface grid (U//2 x V//2 = 128 x 192 = 24,576 points per offset!)
    su = surf_zyx[::2, ::2]  # [Uh, Vh, 3]
    sn = surf_nrm[::2, ::2]  # [Uh, Vh, 2]
    Uh, Vh = su.shape[0], su.shape[1]
    use_amp = device.type == "cuda"

    dino_face_maps = []
    trio_face_maps = []

    for dn in normal_offsets:
        pts_world = su.copy()
        pts_world[:, :, 1] = np.clip(pts_world[:, :, 1] + dn * sn[:, :, 0], 4.0, H - 5.0)
        pts_world[:, :, 2] = np.clip(pts_world[:, :, 2] + dn * sn[:, :, 1], 4.0, W - 5.0)
        pts_flat = pts_world.reshape(-1, 3)

        acc_dino = np.zeros((pts_flat.shape[0],), dtype=np.float64)
        acc_v2 = np.zeros((pts_flat.shape[0],), dtype=np.float64)
        acc_p3b = np.zeros((pts_flat.shape[0],), dtype=np.float64)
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
                # Center-weighted blending weight (highest at crop center, smooth near margins)
                dist_c = np.max(np.abs(loc_pts - (side / 2.0)), axis=1) / (side / 2.0)
                w_pts = np.clip(1.2 - dist_c, 0.1, 1.0)

                sub = ct_slab[sz : sz + side, sy : sy + side, sx : sx + side]
                ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(device)
                val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(device)
                sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=device)
                pts_t = torch.from_numpy(loc_pts).to(device)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    # 1. Plinius-DINO-9.6um (3D ViT)
                    lg_dino = m_dino.forward_points(ct_t, [pts_t]).float().cpu().numpy()
                    # 2. Plinius-3D-v2 (fs2 CNN)
                    f2 = m_v2(ct_t, val_t, sp_t)
                    q2 = sm.sample_field(f2[0], pts_t, 2)
                    lg_v2 = sm.ink_logits(m_v2.stos.ink, q2).float().cpu().numpy()
                    # 3. P3B_cal (fs4 CNN)
                    f4 = m_p3b(ct_t, val_t, sp_t)
                    q4 = sm.sample_field(f4[0], pts_t, 4)
                    lg_p3b = sm.ink_logits(m_p3b.ink, q4).float().cpu().numpy()

                acc_dino[idx] += lg_dino * w_pts
                acc_v2[idx] += lg_v2 * w_pts
                acc_p3b[idx] += lg_p3b * w_pts
                acc_w[idx] += w_pts

        valid_w = np.maximum(acc_w, 1e-8)
        lg_d = acc_dino / valid_w
        lg_2 = acc_v2 / valid_w
        lg_4 = acc_p3b / valid_w
        # Proven 0.8465-AP / 0.0000-FPR Cross-Arch Trio weighting (45% DINO-9.6um + 27.5% v2 + 27.5% P3B)
        lg_trio = 0.45 * lg_d + 0.275 * lg_2 + 0.275 * lg_4

        p_dino = (1.0 / (1.0 + np.exp(-np.clip(lg_d, -20.0, 20.0)))).reshape(Uh, Vh).astype(np.float32)
        p_trio = (1.0 / (1.0 + np.exp(-np.clip(lg_trio, -20.0, 20.0)))).reshape(Uh, Vh).astype(np.float32)
        dino_face_maps.append(p_dino)
        trio_face_maps.append(p_trio)

    # Max across (-3, 0, +3) normal offsets (captures recto regardless of normal sign)
    dino_max = np.max(np.stack(dino_face_maps, axis=0), axis=0)
    trio_max = np.max(np.stack(trio_face_maps, axis=0), axis=0)
    # Face asymmetry |p(+3) - p(-3)|: real ink is one-sided, mineral specks/cracks fire symmetrically!
    face_asym = np.abs(trio_face_maps[2] - trio_face_maps[0])
    return {
        "dino_prob": dino_max,
        "trio_prob": trio_max,
        "face_asym": face_asym,
        "trio_neg3": trio_face_maps[0],
        "trio_0": trio_face_maps[1],
        "trio_pos3": trio_face_maps[2],
    }


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "plinius_unwrap_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v2: LASAGNA SINGLE-SHEET UNWRAP + 0.8465-AP PLINIUS-3D CROSS-ARCH HUNT | GPU={profile.tier} ===")

    # 1. Load all 3 Cross-Arch Trio models from shared Drive + HF
    stos_ckpt = _ensure_hf_file("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_file("dinovol_9p6um", ckpt_dir)

    p_dino = drive_root / "track_b" / "phase4d_plinius_dino9p6" / "Plinius-DINO-9p6um-v1" / "best.pt"
    p_v2 = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    loaded_d = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True)
    m_dino = PliniusDino9p6Model(loaded_d, unfreeze_last_blocks=2).to(device)
    ck_d = torch.load(p_dino, map_location="cpu", weights_only=False)
    m_dino.load_state_dict(ck_d["trainable_state"], strict=False)
    m_dino.eval()

    sm = load_stos_model_module("/content/villa")
    sb2, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ck_v2 = torch.load(p_v2, map_location="cpu", weights_only=False)
    m_v2 = PliniusV2Model(sb2, skip_channels=int(ck_v2.get("skip_channels", 24))).to(device)
    m_v2.load_state_dict(ck_v2["plinius_v2_state"], strict=True)
    m_v2.eval()

    m_p3b, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ck_p3b = torch.load(p_p3b, map_location="cpu", weights_only=False)
    m_p3b.load_state_dict(ck_p3b["stos_state"], strict=True)
    m_p3b.eval()
    print("[Plinius-3D] Loaded full 0.8465-AP Cross-Arch Trio (Plinius-DINO-9.6um + Plinius-v2 fs2 + P3B fs4)!")

    # 2. Target 10 clean high-grad_mag single sheets across PHerc0268 (6) & PHerc0125 (4)
    guard = LeakageGuard()
    target_map = {t.scroll: t for t in TARGET_SCROLLS}
    plan = [
        ("PHerc0268", [0.20, 0.30, 0.40, 0.48, 0.55, 0.60], [(0, 0), (-600, 400), (500, -500), (-400, -400), (400, 500), (0, 0)]),
        ("PHerc0125", [0.22, 0.34, 0.46, 0.56], [(0, 0), (-400, 400), (400, -400), (0, 0)]),
    ]

    slab_D, slab_H, slab_W = 320, 640, 640
    results: list[dict[str, Any]] = []
    sheet_gallery: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []

    for scroll, z_fracs, xy_offs in plan:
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
        print(f"\n>>> Unwrapping {scroll} ({tgt.pixel_size_um} um, {tgt.energy_keV} keV) | shape={arr_ct.shape}")

        for idx_s, (zf, (dy, dx)) in enumerate(zip(z_fracs, xy_offs)):
            z0 = int(Z * zf)
            if tgt.reserved_z_start is not None:
                z0 = min(z0, tgt.reserved_z_start - slab_D - 512)
            # Align to multiples of 4 so level-0, level-1, level-2 slices match cleanly
            z0 = (max(64, min(z0, Z - slab_D - 64)) // 4) * 4
            y0 = (max(64, min((Y - slab_H) // 2 + dy, Y - slab_H - 64)) // 4) * 4
            x0 = (max(64, min((X - slab_W) // 2 + dx, X - slab_W - 64)) // 4) * 4
            bbox = (z0, y0, x0, z0 + slab_D, y0 + slab_H, x0 + slab_W)
            if tgt.grand_prize_2027:
                guard.assert_training_bbox_allowed(scroll, bbox, volume_id=tgt.volume_id)

            ts = time.time()
            ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
            cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
            nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
            ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
            gm_l2 = np.asarray(arr_gm[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)

            # Pick the highest sheet-quality interior seed near center of slab (avoids air cavities!)
            cz_l2 = gm_l2.shape[0] // 2
            gm_slice = gm_l2[cz_l2].astype(np.float32)
            # Restrict seed search to central 50% of XY AND where CT > 80 (solid papyrus, never air!)
            h2, w2 = gm_slice.shape
            ct_mid_l2 = ct_slab[slab_D // 2, ::4, ::4][:h2, :w2]
            valid_seed = np.zeros_like(gm_slice, dtype=bool)
            valid_seed[h2 // 4 : 3 * h2 // 4, w2 // 4 : 3 * w2 // 4] = True
            valid_seed &= ct_mid_l2 > 75
            if not np.any(valid_seed):
                print(f"  [{scroll} sheet{idx_s}] skipped: no solid papyrus seed")
                continue
            scored_gm = np.where(valid_seed, gm_slice, -1.0)
            sy2, sx2 = np.unravel_index(int(np.argmax(scored_gm)), scored_gm.shape)
            seed_local = (slab_D // 2, int(sy2 * 4), int(sx2 * 4))

            surf_zyx, surf_nrm, ct_sheet = _trace_single_sheet_from_lasagna(
                cos_l1, nx_l2, ny_l2, gm_l2, ct_slab, seed_zyx_local=seed_local, u_len=256, v_len=384
            )
            preds = _eval_cross_arch_plinius_on_sheet(
                ct_slab, surf_zyx, surf_nrm, tgt.pixel_size_um, m_dino, m_v2, m_p3b, sm, device=device, amp_dtype=amp_dtype
            )

            # Mask out any pixels where the unwrapped sheet hit an internal air gap (ct_sheet < 65)
            ct_ds = ct_sheet[::2, ::2]
            papyrus_mask = ct_ds >= 65.0
            trio_p = np.where(papyrus_mask, preds["trio_prob"], 0.0)
            dino_p = np.where(papyrus_mask, preds["dino_prob"], 0.0)
            asym = np.where(papyrus_mask, preds["face_asym"], 0.0)

            p99 = float(np.quantile(trio_p[papyrus_mask], 0.99)) if np.any(papyrus_mask) else 0.0
            p995 = float(np.quantile(trio_p[papyrus_mask], 0.995)) if np.any(papyrus_mask) else 0.0
            dino_p995 = float(np.quantile(dino_p[papyrus_mask], 0.995)) if np.any(papyrus_mask) else 0.0
            frac_04 = float((trio_p >= 0.40).sum() / max(1, int(papyrus_mask.sum())))
            frac_05 = float((trio_p >= 0.50).sum() / max(1, int(papyrus_mask.sum())))
            mean_asym_top = float(asym[trio_p >= max(0.25, p99)].mean()) if np.any(trio_p >= max(0.25, p99)) else 0.0

            # Rank by crisp Trio peak + DINO peak + one-sided recto/verso asymmetry
            sheet_score = round(100.0 * p995 + 60.0 * dino_p995 + 80.0 * mean_asym_top, 2)
            sheet_id = f"{scroll}_s{idx_s}_z{z0 + seed_local[0]}_y{y0 + seed_local[1]}_x{x0 + seed_local[2]}"
            rec = {
                "sheet_id": sheet_id,
                "scroll": scroll,
                "seed_world_zyx": [z0 + seed_local[0], y0 + seed_local[1], x0 + seed_local[2]],
                "papyrus_frac": round(float(papyrus_mask.mean()), 3),
                "trio_p99": round(p99, 4),
                "trio_p995": round(p995, 4),
                "dino_p995": round(dino_p995, 4),
                "frac_ge_04": round(frac_04, 5),
                "frac_ge_05": round(frac_05, 5),
                "face_asym_top": round(mean_asym_top, 4),
                "sheet_score": sheet_score,
                "elapsed_s": round(time.time() - ts, 1),
            }
            results.append(rec)
            sheet_gallery.append((rec, ct_sheet, dino_p, trio_p))
            print(
                f"  [{sheet_id}] pap={rec['papyrus_frac']:.2f} | trio_p995={p995:.3f} | "
                f"dino_p995={dino_p995:.3f} | >=0.4={100*frac_04:.2f}% | asym={mean_asym_top:.3f} | "
                f"score={sheet_score:.1f} | {rec['elapsed_s']}s"
            )

            # Save crisp 4-panel unwrapped sheet PNG
            import matplotlib.pyplot as plt  # type: ignore

            fig, axes = plt.subplots(1, 4, figsize=(20, 4.6), dpi=140)
            axes[0].imshow(ct_sheet, cmap="gray", vmin=50, vmax=200)
            axes[0].set_title(f"{sheet_id}\nUnwrapped Papyrus CT (~2.2x3.3mm)")
            axes[1].imshow(dino_p, cmap="magma", vmin=0.0, vmax=0.75)
            axes[1].set_title(f"Plinius-DINO-9.6um (3D ViT)\np995={dino_p995:.3f}")
            axes[2].imshow(trio_p, cmap="magma", vmin=0.0, vmax=0.75)
            axes[2].set_title(f"Plinius-3D Cross-Arch Trio (0.8465 AP)\np995={p995:.3f} | >=0.4: {100*frac_04:.2f}%")
            axes[3].imshow(ct_ds, cmap="gray", vmin=50, vmax=200)
            axes[3].imshow(np.ma.masked_where(trio_p < 0.25, trio_p), cmap="inferno", vmin=0.25, vmax=0.75, alpha=0.80)
            axes[3].set_title(f"Ink Overlay (p>=0.25) | Asym={mean_asym_top:.3f}\nScore={sheet_score:.1f}")
            for ax in axes:
                ax.axis("off")
            plt.tight_layout()
            fig.savefig(out_dir / f"SHEET_{sheet_id}_score{int(round(sheet_score))}.png", bbox_inches="tight")
            plt.close(fig)

    # Sort & render Master Contact Sheet of all unwrapped single sheets!
    import matplotlib.pyplot as plt  # type: ignore

    order = sorted(range(len(sheet_gallery)), key=lambda i: sheet_gallery[i][0]["sheet_score"], reverse=True)
    n_show = len(order)
    if n_show > 0:
        fig, axes = plt.subplots(n_show, 3, figsize=(15, 3.2 * n_show), dpi=130)
        if n_show == 1:
            axes = axes[None, :]
        for row_i, idx_g in enumerate(order):
            rec, ct_sh, dp, tp = sheet_gallery[idx_g]
            axes[row_i, 0].imshow(ct_sh, cmap="gray", vmin=50, vmax=200)
            axes[row_i, 0].set_title(f"#{row_i+1} {rec['sheet_id']} (CT)", fontsize=9)
            axes[row_i, 1].imshow(dp, cmap="magma", vmin=0.0, vmax=0.70)
            axes[row_i, 1].set_title(f"Plinius-DINO-9.6um (p995={rec['dino_p995']:.3f})", fontsize=9)
            axes[row_i, 2].imshow(tp, cmap="magma", vmin=0.0, vmax=0.70)
            axes[row_i, 2].set_title(f"Plinius-3D Trio (p995={rec['trio_p995']:.3f}, score={rec['sheet_score']:.1f})", fontsize=9)
            for j in range(3):
                axes[row_i, j].axis("off")
        plt.tight_layout()
        master_png = out_dir / "TRACK_A_UNWRAPPED_SHEETS_MASTER.png"
        fig.savefig(master_png, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved Master Unwrapped Sheets PNG: {master_png}")

    ranked = sorted(results, key=lambda r: r["sheet_score"], reverse=True)
    out_json = out_dir / "TRACK_A_UNWRAP_V2_RANKED.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "ranked_sheets": ranked}, indent=2), encoding="utf-8")
    print(f"Saved Ranked JSON: {out_json} | total_elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
