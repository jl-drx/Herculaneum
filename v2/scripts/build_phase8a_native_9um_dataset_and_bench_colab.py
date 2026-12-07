"""Phase 8A: Native 8.64-9.36 um (113-116 keV) 3D Corpus Builder & Locked Unseen Native Benchmark!

Closes the #1 domain gap uncovered during our legal Rule-L81 top-z audit:
  `Plinius-3D-v5` was trained strictly on 4x-downsampled 2.4 um scans (PHerc1667, PHerc0139,
  PHercParis4, PHerc0500P2), whereas all 13 Grand Prize 2027 volumes are NATIVE 8.64 um (116 keV)
  or 9.362 um (113 keV) scans with higher synchrotron noise & different phase-contrast halos.

100% GATE-1 ZERO-LEAKAGE COMPLIANT (ZERO Grand Prize 2027 volumes touched!):
  - Native Training Scrolls (non-reserved):
      * PHerc0139  (native 9.362 um 113 keV, 38 segments w/ 2.4 um HR answer keys -> 180 160^3 crops)
      * PHerc0500P2 (native 9.362 um 113 keV, 46 segments w/ 2.2 um HR answer keys -> 160 160^3 crops)
  - Locked Unseen Native Validation Scrolls (100% HELD OUT, non-reserved):
      * PHerc0814  (native 9.362 um 113 keV, 19 segments -> 16 crops @ 160^3 & 224^3)
      * PHerc0009B (native 8.640 um 116 keV, 18 segments -> 16 crops @ 160^3 & 224^3)
      * PHerc0841  (native 9.366 um 113 keV,  3 segments -> 12 crops @ 160^3 & 224^3)

For every crop, extracts:
  - cls=1 (ink): high-confidence HR answer-key ink strokes projected via exact `-on-<vol>.tifxyz`
  - cls=0 (blank): clean blank papyrus pixels far from ink strokes
  - cls=2 (off-recto anti-bleed): +/-6 vox along the exact tifxyz surface normal onto neighbor wraps!

Also runs an immediate baseline evaluation of Official B0 (`stos`) vs `Plinius-3D-v5` (`MultiScale-B`,
`TriFOV`, and single 3D ViT `d3s1`) on the brand-new Locked Unseen Native 113/116 keV Benchmark!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile
import time
from typing import Any
import urllib.request

import numpy as np
import tifffile  # type: ignore
import torch

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import FRONTIER_MODELS, S3_METADATA_URL, S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import fetch_s3_bytes_safe, select_gpu_profile
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import CropSample, open_s3_zarr_array

from build_plinius_v5_release_bundle_colab import _detailed_eval  # type: ignore
from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore


NATIVE_VOLUMES: dict[str, tuple[str, float]] = {
    "PHerc0139": (S3_PUBLIC_ROOT + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr", 9.362),
    "PHerc0500P2": (S3_PUBLIC_ROOT + "PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr", 9.362),
    "PHerc0814": (S3_PUBLIC_ROOT + "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr", 9.362),
    "PHerc0009B": (S3_PUBLIC_ROOT + "PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr", 8.640),
    "PHerc0841": (S3_PUBLIC_ROOT + "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", 9.366),
}


def _fetch_bytes_retry(url: str, retries: int = 4) -> bytes:
    last_exc: Exception | None = None
    for i in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=45).read()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (i + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_exc}")


def _open_zarr_retry(url: str, retries: int = 4) -> Any:
    last_exc: Exception | None = None
    for i in range(retries):
        try:
            return open_s3_zarr_array(url, resolution=0)
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Failed opening zarr {url}: {last_exc}")


def _discover_paired_segments(meta: dict[str, Any], scroll: str) -> list[dict[str, str]]:
    """Return segments having BOTH a native 8.6-9.4um tifxyz AND a 1.1-2.4um HR answer-key ink TIF."""
    vol_id = NATIVE_VOLUMES[scroll][0].split("/")[-1].split("-")[0]
    segs = meta[scroll].get("segments", {})
    out: list[dict[str, str]] = []
    for sid, seg in sorted(segs.items()):
        t9 = [
            d["origins"][0]["path"]
            for d in seg.get("data", [])
            if d.get("type") == "tifxyz-transformed"
            and vol_id in d["origins"][0]["path"]
            and "-t2." not in d["origins"][0]["path"]
        ]
        # Prefer 2.4um new_canon_autoresearch_recipe (consistent across all 5 scrolls!)
        gts = [
            d["origins"][0]["path"]
            for d in seg.get("data", [])
            if d.get("type") == "ink-detection"
            and any(u in d["origins"][0]["path"] for u in ("2.399um", "2.401um", "2.403um", "2.215um"))
        ]
        if t9 and gts:
            gt_pick = next((g for g in gts if "new_canon_autoresearch" in g), gts[0])
            out.append({"sid": sid, "tifxyz": S3_PUBLIC_ROOT + t9[0], "gt_ink": S3_PUBLIC_ROOT + gt_pick})
    return out


def _extract_segment_points_and_normals(seg_info: dict[str, str]) -> dict[str, Any] | None:
    """Upsample tifxyz to native voxel grid, align 2.4um HR ink answer key, and return 3D (pts, cls)."""
    from scipy.ndimage import binary_erosion, maximum_filter, zoom  # type: ignore

    t9 = seg_info["tifxyz"]
    meta_j = json.loads(_fetch_bytes_retry(t9 + "meta.json").decode("utf-8"))
    scale = float(meta_j.get("scale", [0.05, 0.05])[0])
    s_inv = max(1, int(round(1.0 / max(scale, 1e-4))))

    xg = tifffile.imread(io.BytesIO(_fetch_bytes_retry(t9 + "x.tif"))).astype(np.float32)
    yg = tifffile.imread(io.BytesIO(_fetch_bytes_retry(t9 + "y.tif"))).astype(np.float32)
    zg = tifffile.imread(io.BytesIO(_fetch_bytes_retry(t9 + "z.tif"))).astype(np.float32)
    valid_g = binary_erosion((zg > 0) & (yg > 0) & (xg > 0), iterations=1)
    if int(valid_g.sum()) < 16:
        return None

    gt_hr = tifffile.imread(io.BytesIO(_fetch_bytes_retry(seg_info["gt_ink"])))
    if gt_hr.ndim == 3:
        gt_hr = gt_hr[..., 0]
    gt_hr = gt_hr.astype(np.float32)
    if float(gt_hr.max()) < 90.0:
        return None

    # Compute surface normals on the coarse tifxyz grid (1 step = s_inv native voxels)
    dz_u, dz_v = np.gradient(zg)
    dy_u, dy_v = np.gradient(yg)
    dx_u, dx_v = np.gradient(xg)
    # Tangent vectors Tu = (dz_u, dy_u, dx_u), Tv = (dz_v, dy_v, dx_v) -> normal = Tu x Tv
    nz_g = dy_u * dx_v - dx_u * dy_v
    ny_g = dx_u * dz_v - dz_u * dx_v
    nx_g = dz_u * dy_v - dy_u * dz_v
    nrm_g = np.sqrt(nz_g**2 + ny_g**2 + nx_g**2) + 1e-6
    nz_g, ny_g, nx_g = nz_g / nrm_g, ny_g / nrm_g, nx_g / nrm_g

    # Upsample to 1/2 native voxel spacing (stride-2 in native pixels -> plenty dense, 4x faster!)
    stride_sub = 2
    sub_fac = max(1, s_inv // stride_sub)
    Hs, Ws = xg.shape[0] * sub_fac, xg.shape[1] * sub_fac

    # Bilinear interpolation strictly inside valid grid cells
    r_ax = np.linspace(0.0, xg.shape[0] - 1.0, Hs, dtype=np.float32)
    c_ax = np.linspace(0.0, xg.shape[1] - 1.0, Ws, dtype=np.float32)
    rr, cc = np.meshgrid(r_ax, c_ax, indexing="ij")
    from scipy.ndimage import map_coordinates  # type: ignore

    coords = np.stack([rr, cc], axis=0)
    z_s = map_coordinates(zg, coords, order=1, mode="nearest")
    y_s = map_coordinates(yg, coords, order=1, mode="nearest")
    x_s = map_coordinates(xg, coords, order=1, mode="nearest")
    v_s = map_coordinates(valid_g.astype(np.float32), coords, order=0, mode="nearest") > 0.5
    nz_s = map_coordinates(nz_g, coords, order=1, mode="nearest")
    ny_s = map_coordinates(ny_g, coords, order=1, mode="nearest")
    nx_s = map_coordinates(nx_g, coords, order=1, mode="nearest")

    # Map HR gt_ink cleanly onto exact same (Hs, Ws) grid using fast OpenCV INTER_AREA (~20x faster than scipy.zoom!)
    import cv2  # type: ignore

    gt_s = cv2.resize(gt_hr, (Ws, Hs), interpolation=cv2.INTER_AREA).astype(np.float32)
    gt_dil = maximum_filter(gt_s, size=7)

    # new_canon_autoresearch_recipe.tif encoding (verified across all 5 native scrolls):
    #   0      = outside segment mask (NEVER real papyrus!)
    #   25..48 = real blank papyrus (p50 ~ 32-33)
    #   >= 165 = crisp high-confidence HR ink strokes (p95 ~ 235, max ~ 246)
    pos_m = v_s & (gt_s >= 165.0)
    neg_m = v_s & (gt_s >= 24.0) & (gt_s <= 46.0) & (gt_dil <= 58.0)
    if int(pos_m.sum()) < 20 or int(neg_m.sum()) < 40:
        return None

    return {
        "sid": seg_info["sid"],
        "z_s": z_s,
        "y_s": y_s,
        "x_s": x_s,
        "nz_s": nz_s,
        "ny_s": ny_s,
        "nx_s": nx_s,
        "pos_m": pos_m,
        "neg_m": neg_m,
    }


def _sample_native_crops_for_scroll(
    meta: dict[str, Any],
    scroll: str,
    target_crops: int,
    crop_side: int,
    out_dir: Path,
    rng: np.random.Generator,
    max_workers: int = 8,
) -> list[CropSample]:
    """Build balanced native-resolution 3D crops with recto ink, clean blank, and off-sheet anti-bleed labels."""
    vol_url, spacing_um = NATIVE_VOLUMES[scroll]
    arr = _open_zarr_retry(vol_url)
    Z, Y, X = (int(v) for v in arr.shape)
    segs = _discover_paired_segments(meta, scroll)
    rng.shuffle(segs)

    # Extract candidate 3D labeled points in parallel across segments (~6x faster!)
    seg_data_list: list[dict[str, Any]] = []
    want_segs = max(4, min(len(segs), target_crops // 6 + 4))
    cand_segs = segs[: min(len(segs), max(want_segs + 4, 10))]
    def _safe_extract(s: dict[str, str]) -> dict[str, Any] | None:
        try:
            return _extract_segment_points_and_normals(s)
        except Exception as exc:
            print(f"    [{scroll} {s['sid']}] skip: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(cand_segs)))) as seg_ex:
        for sd in seg_ex.map(_safe_extract, cand_segs):
            if sd is not None:
                seg_data_list.append(sd)
            if len(seg_data_list) >= want_segs:
                break

    if not seg_data_list:
        print(f"  [{scroll}] WARNING: no valid segments extracted!")
        return []

    # Propose spatially well-separated crop centers across all loaded segments (mixing ink-rich & blank-rich centers)
    per_seg_quota = max(1, int(np.ceil(target_crops / float(len(seg_data_list)))))
    proposals: list[dict[str, Any]] = []
    half = crop_side // 2
    min_sep = crop_side * 0.45

    for sd in seg_data_list:
        pr, pc = np.where(sd["pos_m"])
        nr, nc = np.where(sd["neg_m"])
        # Build full arrays of pos/neg 3D coords for fast in-crop lookup
        pos_zyx = np.stack([sd["z_s"][pr, pc], sd["y_s"][pr, pc], sd["x_s"][pr, pc]], axis=1).astype(np.float32)
        pos_nrm = np.stack([sd["nz_s"][pr, pc], sd["ny_s"][pr, pc], sd["nx_s"][pr, pc]], axis=1).astype(np.float32)
        neg_zyx = np.stack([sd["z_s"][nr, nc], sd["y_s"][nr, nc], sd["x_s"][nr, nc]], axis=1).astype(np.float32)

        # Pick 75% centers near ink, 25% centers near blank papyrus
        cand_idx_p = rng.permutation(len(pos_zyx))
        cand_idx_n = rng.permutation(len(neg_zyx))
        picked_centers: list[np.ndarray] = []

        def _try_center(ctr: np.ndarray) -> bool:
            if any(np.linalg.norm(ctr - c0) < min_sep for c0 in picked_centers):
                return False
            oz = int(np.clip(round(float(ctr[0]) - half), 8, Z - crop_side - 8))
            oy = int(np.clip(round(float(ctr[1]) - half), 8, Y - crop_side - 8))
            ox = int(np.clip(round(float(ctr[2]) - half), 8, X - crop_side - 8))
            lo = np.array([oz + 10, oy + 10, ox + 10], dtype=np.float32)
            hi = np.array([oz + crop_side - 11, oy + crop_side - 11, ox + crop_side - 11], dtype=np.float32)

            mp = np.all((pos_zyx >= lo) & (pos_zyx <= hi), axis=1)
            mn = np.all((neg_zyx >= lo) & (neg_zyx <= hi), axis=1)
            ip = np.where(mp)[0]
            in_ = np.where(mn)[0]
            if ip.size + in_.size < 60:
                return False

            # Cap to crisp balanced point sets per crop (max 320 ink, 320 blank, 160 off-sheet anti-bleed)
            if ip.size > 320:
                ip = rng.choice(ip, 320, replace=False)
            if in_.size > 320:
                in_ = rng.choice(in_, 320, replace=False)

            pts_list = []
            cls_list = []
            if ip.size > 0:
                p_loc = pos_zyx[ip] - np.array([oz, oy, ox], dtype=np.float32)
                pts_list.append(p_loc)
                cls_list.append(np.ones((ip.size,), dtype=np.int64))
                # Add off-sheet anti-bleed negatives (+/-6 vox along exact tifxyz normal!)
                n_off = min(160, ip.size)
                ioff = rng.choice(ip, n_off, replace=False)
                sgn = rng.choice([-6.0, 6.0], size=(n_off, 1)).astype(np.float32)
                off_loc = (pos_zyx[ioff] + sgn * pos_nrm[ioff]) - np.array([oz, oy, ox], dtype=np.float32)
                ok_off = np.all((off_loc >= 6.0) & (off_loc <= crop_side - 7.0), axis=1)
                if np.any(ok_off):
                    pts_list.append(off_loc[ok_off])
                    cls_list.append(np.full((int(ok_off.sum()),), 2, dtype=np.int64))
            if in_.size > 0:
                n_loc = neg_zyx[in_] - np.array([oz, oy, ox], dtype=np.float32)
                pts_list.append(n_loc)
                cls_list.append(np.zeros((in_.size,), dtype=np.int64))

            pts_all = np.concatenate(pts_list, axis=0).astype(np.float32)
            cls_all = np.concatenate(cls_list, axis=0).astype(np.int64)
            picked_centers.append(ctr)
            proposals.append({
                "scroll": scroll,
                "sid": sd["sid"],
                "oz": oz,
                "oy": oy,
                "ox": ox,
                "pts": pts_all,
                "cls": cls_all,
            })
            return True

        n_ink_want = max(1, int(round(per_seg_quota * 0.78)))
        got = 0
        for idx in cand_idx_p:
            if got >= n_ink_want:
                break
            if _try_center(pos_zyx[idx]):
                got += 1
        for idx in cand_idx_n:
            if got >= per_seg_quota:
                break
            if _try_center(neg_zyx[idx]):
                got += 1

    rng.shuffle(proposals)
    proposals = proposals[:target_crops]
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_one(i: int, prop: dict[str, Any]) -> CropSample | None:
        oz, oy, ox = prop["oz"], prop["oy"], prop["ox"]
        p_npz = out_dir / f"p8_{scroll}_s{prop['sid']}_z{oz}_y{oy}_x{ox}.npz"
        pts_f = prop["pts"].astype(np.float32)
        cls_i = prop["cls"].astype(np.int16)
        if not p_npz.exists():
            arr_loc = _open_zarr_retry(vol_url)
            ct_u8 = np.asarray(arr_loc[oz : oz + crop_side, oy : oy + crop_side, ox : ox + crop_side], dtype=np.uint8)
            if ct_u8.shape != (crop_side, crop_side, crop_side):
                ct_u8 = np.pad(ct_u8, [(0, crop_side - d) for d in ct_u8.shape], mode="constant")
            if int(ct_u8.max()) < 60:
                return None
            # Verify on-sheet labels (cls 0 blank & cls 1 ink) sit on actual papyrus (ct >= 45, not masked 0-border!)
            p_int = np.clip(np.round(pts_f).astype(np.int32), 0, crop_side - 1)
            ct_at = ct_u8[p_int[:, 0], p_int[:, 1], p_int[:, 2]]
            keep = (cls_i == 2) | (ct_at >= 45)
            pts_f = pts_f[keep]
            cls_i = cls_i[keep]
            if int((cls_i == 1).sum()) + int((cls_i == 0).sum()) < 24:
                return None
            np.savez_compressed(p_npz, ct_u8=ct_u8, pts_zyx=pts_f, cls_id=cls_i)
        else:
            d_ex = np.load(p_npz)
            cls_i = d_ex["cls_id"].astype(np.int16)
        return CropSample(
            scroll=scroll,
            spacing_um=spacing_um,
            crop_path=str(p_npz),
            n_pos=int((cls_i == 1).sum()),
            n_neg=int((cls_i != 1).sum()),
            n_off_recto=int((cls_i >= 2).sum()),
        )

    samples: list[CropSample] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_one, i, pr) for i, pr in enumerate(proposals)]
        for f in as_completed(futs):
            try:
                res = f.result()
                if res is not None:
                    samples.append(res)
            except Exception as exc:
                print(f"    [{scroll}] fetch err: {exc}")
    samples.sort(key=lambda s: s.crop_path)
    return samples


def _expand_native_samples_to_224(samples_160: list[CropSample], out_dir: Path, max_workers: int = 8) -> list[CropSample]:
    """Expand exact native 160^3 validation crops to bit-for-bit matched 224^3 crops (PR #2857 <= 2.50 mm!)."""
    from herculaneum_v2.plinius import parse_crop_origin_zyx

    out_dir.mkdir(parents=True, exist_ok=True)
    delta = (224 - 160) // 2  # +32 voxels on each side

    def _do_one(s: CropSample) -> CropSample | None:
        vol_url, spacing_um = NATIVE_VOLUMES[s.scroll]
        orig = parse_crop_origin_zyx(s.crop_path)
        assert orig is not None, f"Cannot parse origin from {s.crop_path}"
        oz, oy, ox = orig
        nz0, ny0, nx0 = max(0, oz - delta), max(0, oy - delta), max(0, ox - delta)
        dz, dy, dx = oz - nz0, oy - ny0, ox - nx0
        p224 = out_dir / f"p8_224_{s.scroll}_z{nz0}_y{ny0}_x{nx0}.npz"
        d160 = np.load(s.crop_path)
        pts224 = (d160["pts_zyx"] + np.array([dz, dy, dx], dtype=np.float32)).astype(np.float32)
        cls_i = d160["cls_id"].astype(np.int16)
        if not p224.exists():
            arr = _open_zarr_retry(vol_url)
            Z, Y, X = (int(v) for v in arr.shape)
            ct = np.asarray(arr[nz0 : min(Z, nz0 + 224), ny0 : min(Y, ny0 + 224), nx0 : min(X, nx0 + 224)], dtype=np.uint8)
            if ct.shape != (224, 224, 224):
                ct = np.pad(ct, [(0, 224 - d) for d in ct.shape], mode="constant")
            assert np.array_equal(ct[dz : dz + 160, dy : dy + 160, dx : dx + 160], d160["ct_u8"]), f"Center mismatch on {s.crop_path}!"
            np.savez_compressed(p224, ct_u8=ct, pts_zyx=pts224, cls_id=cls_i)
        return CropSample(
            scroll=s.scroll,
            spacing_um=spacing_um,
            crop_path=str(p224),
            n_pos=int((cls_i == 1).sum()),
            n_neg=int((cls_i != 1).sum()),
            n_off_recto=int((cls_i >= 2).sum()),
        )

    out: list[CropSample] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_do_one, samples_160):
            if res is not None:
                out.append(res)
    return out


def _build_aligned_core_val_triplets(
    val_160: list[CropSample],
    val_224: list[CropSample],
    out_dir: Path,
) -> tuple[list[CropSample], list[CropSample], list[CropSample]]:
    """Produce bit-for-bit matched (128^3, 160^3, 224^3) native eval triplets querying the EXACT SAME points!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    off = (160 - 128) // 2  # 16
    s128_list, s160_list, s224_list = [], [], []
    for i, (s160, s224) in enumerate(zip(val_160, val_224)):
        d160 = np.load(s160.crop_path)
        d224 = np.load(s224.crop_path)
        pts160 = d160["pts_zyx"]
        cls_i = d160["cls_id"]
        pts128 = pts160 - np.array([off, off, off], dtype=np.float32)
        in_m = np.all((pts128 >= 2.0) & (pts128 <= 125.0), axis=1)
        if int(in_m.sum()) < 10:
            continue
        c_k = cls_i[in_m].astype(np.int16)
        p128_path = out_dir / f"core128_{i:03d}_{s160.scroll}.npz"
        p160_path = out_dir / f"core160_{i:03d}_{s160.scroll}.npz"
        p224_path = out_dir / f"core224_{i:03d}_{s160.scroll}.npz"
        np.savez_compressed(p128_path, ct_u8=d160["ct_u8"][off : off + 128, off : off + 128, off : off + 128], pts_zyx=pts128[in_m].astype(np.float32), cls_id=c_k)
        np.savez_compressed(p160_path, ct_u8=d160["ct_u8"], pts_zyx=pts160[in_m].astype(np.float32), cls_id=c_k)
        np.savez_compressed(p224_path, ct_u8=d224["ct_u8"], pts_zyx=d224["pts_zyx"][in_m].astype(np.float32), cls_id=c_k)
        kw = dict(scroll=s160.scroll, spacing_um=s160.spacing_um, n_pos=int((c_k == 1).sum()), n_neg=int((c_k != 1).sum()), n_off_recto=int((c_k >= 2).sum()))
        s128_list.append(CropSample(crop_path=str(p128_path), **kw))
        s160_list.append(CropSample(crop_path=str(p160_path), **kw))
        s224_list.append(CropSample(crop_path=str(p224_path), **kw))
    return s128_list, s160_list, s224_list


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    release_dir = drive_root / "releases" / "plinius_3d_v5_submission"
    native_dir = cache_dir / "crops_native_9um_phase8_v2"
    out_dir = drive_root / "track_b" / "phase8a_native_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gate 1 Guard check: verify ZERO of our 5 native scrolls are in Grand Prize 2027 reserved list!
    guard = LeakageGuard()
    for sc in NATIVE_VOLUMES:
        assert guard.lookup(sc) is None, f"LEAKAGE VIOLATION: {sc} is reserved!"
    print("=== PHASE 8A-v2: CLEAN NATIVE 8.64-9.36 um (113-116 keV) 3D CORPUS & LOCKED BENCHMARK ===")
    print("Gate 1 PASS: All 5 scrolls (PHerc0139, PHerc0500P2, PHerc0814, PHerc0009B, PHerc0841) are 100% NON-RESERVED!")

    raw = fetch_s3_bytes_safe(S3_METADATA_URL)
    meta = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)["samples"]
    rng = np.random.default_rng(808)

    tar_path = drive_root / "cache" / "crops_native_9um_phase8_v2_s808.tar"
    idx_path = native_dir / "index_native_v2_s808.json"
    if tar_path.exists() and not idx_path.exists():
        print(f"[cache] Extracting existing native corpus from {tar_path} ...")
        native_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(native_dir)

    if idx_path.exists():
        raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        splits = {k: [CropSample(**r) for r in v] for k, v in raw_idx.items()}
        print(f"[cache] Loaded cached native corpus: train={len(splits['train'])}, val_160={len(splits['val_160'])}, val_224={len(splits['val_224'])}")
    else:
        train_samples: list[CropSample] = []
        for sc, n_c in [("PHerc0139", 180), ("PHerc0500P2", 160)]:
            ts = time.time()
            got = _sample_native_crops_for_scroll(meta, sc, n_c, 160, native_dir / "train", rng, max_workers=10)
            train_samples.extend(got)
            print(f"  [TRAIN {sc:10s}] Built {len(got):3d} native 160^3 crops ({time.time()-ts:.1f}s)")

        val_160: list[CropSample] = []
        for sc, n_c in [("PHerc0814", 16), ("PHerc0009B", 16), ("PHerc0841", 12)]:
            ts = time.time()
            got = _sample_native_crops_for_scroll(meta, sc, n_c, 160, native_dir / "val_160", rng, max_workers=10)
            val_160.extend(got)
            print(f"  [VAL   {sc:10s}] Built {len(got):3d} native 160^3 crops ({time.time()-ts:.1f}s)")

        val_224 = _expand_native_samples_to_224(val_160, native_dir / "val_224", max_workers=10)
        print(f"  [VAL 224^3] Bit-for-bit verified {len(val_224)} native 224^3 crops!")

        splits = {"train": train_samples, "val_160": val_160, "val_224": val_224}
        from dataclasses import asdict
        idx_obj = {k: [asdict(s) for s in v] for k, v in splits.items()}
        idx_path.write_text(json.dumps(idx_obj, indent=2), encoding="utf-8")

        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w") as tf:
            for sub in ("index_native_v2_s808.json", "train", "val_160", "val_224"):
                tf.add(native_dir / sub, arcname=sub)
        print(f"[cache] Archived CLEAN native 113/116 keV v2 corpus to {tar_path} ({tar_path.stat().st_size/1e6:.1f} MB)!")

    # Print instant per-scroll CT intensity sanity audit to guarantee 100% real blank papyrus vs HR ink!
    for sp_nm in ("train", "val_160"):
        by_s: dict[str, list[CropSample]] = {}
        for s in splits[sp_nm]:
            by_s.setdefault(s.scroll, []).append(s)
        for sc_k, items in sorted(by_s.items()):
            c_vals = {0: [], 1: [], 2: []}
            for s in items:
                d = np.load(s.crop_path)
                ct, pts, ca = d["ct_u8"], d["pts_zyx"], d["cls_id"]
                pi = np.clip(np.round(pts).astype(int), 0, ct.shape[0] - 1)
                vv = ct[pi[:, 0], pi[:, 1], pi[:, 2]]
                for cid in (0, 1, 2):
                    if np.any(ca == cid):
                        c_vals[cid].append(vv[ca == cid])
            parts = []
            for cid, lb in [(1, "ink"), (0, "blank"), (2, "off6")]:
                a = np.concatenate(c_vals[cid]) if c_vals[cid] else np.array([])
                parts.append(f"{lb}(n={len(a)},mean={a.mean() if len(a) else 0:.1f})")
            print(f"  [AUDIT {sp_nm:7s} {sc_k:10s}] " + " | ".join(parts))

    # Render a 3-scroll visual sanity sheet proving exact alignment of native CT & HR ink + REAL blank papyrus!
    import matplotlib.pyplot as plt  # type: ignore

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=140)
    for ax, sc in zip(axes, ("PHerc0814", "PHerc0009B", "PHerc0841")):
        cand = next((s for s in splits["val_160"] if s.scroll == sc and s.n_pos > 20 and s.n_neg > 40), None)
        if cand is not None:
            d = np.load(cand.crop_path)
            ct, pts, cls_a = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            z_med = int(np.median(pts[cls_a == 1, 0]))
            ax.imshow(ct[z_med], cmap="gray", vmin=55, vmax=205)
            near = np.abs(pts[:, 0] - z_med) <= 3.0
            p1 = pts[near & (cls_a == 1)]
            p0 = pts[near & (cls_a == 0)]
            p2 = pts[near & (cls_a == 2)]
            if len(p0): ax.scatter(p0[:, 2], p0[:, 1], s=7, c="#38bdf8", alpha=0.80, label="blank papyrus")
            if len(p2): ax.scatter(p2[:, 2], p2[:, 1], s=6, c="#f97316", alpha=0.70, label="off-sheet +/-6")
            if len(p1): ax.scatter(p1[:, 2], p1[:, 1], s=9, c="#22c55e", alpha=0.95, label="HR ink (>=165)")
            ax.set_title(f"{sc} Native ({cand.spacing_um} um) z={z_med}", fontsize=10, fontweight="bold")
            ax.legend(loc="lower right", fontsize=7)
        ax.axis("off")
    plt.suptitle("Phase 8A-v2 Clean Native 8.64-9.36 um (113-116 keV) Label Alignment Check", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "PHASE8A_V2_NATIVE_ALIGNMENT_SANITY.png", bbox_inches="tight")
    plt.close(fig)

    # Evaluate Official B0 vs Plinius-3D-v5 (MultiScale-B & Single ViT d3s1) on LOCKED UNSEEN NATIVE 113/116 keV!
    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    sm = load_stos_model_module("/content/villa")
    stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)

    # Build exact concentric (128^3, 160^3, 224^3) triplets so every model queries the EXACT SAME native points!
    val_128_core, val_160_core, val_224_core = _build_aligned_core_val_triplets(
        splits["val_160"], splits["val_224"], native_dir / "val_core_triplets"
    )

    print(f"\n=== BENCHMARKING B0 vs PLINIUS-3D-v5 ON UNSEEN NATIVE 113/116 keV ({len(val_128_core)} crops, 1x fast + 8x TTA) ===")
    mv: dict[str, np.ndarray] = {}
    m_b0, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_b0.eval()
    _, rv_b0 = evaluate_stos_with_tta(m_b0, sm, val_128_core, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["b0"] = rv_b0["logits"]
    del m_b0
    torch.cuda.empty_cache()

    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_h = PliniusV2Model(sb, skip_channels=24).to(device)
    m_h.load_state_dict(torch.load(release_dir / "plinius_hires_fs2_v4_160.pt", map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    m_h.eval()
    _, rv = evaluate_plinius_v2_with_tta(m_h, sm, val_160_core, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["h160"] = rv["logits"]
    _, rv = evaluate_plinius_v2_with_tta(m_h, sm, val_224_core, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["h224"] = rv["logits"]
    del m_h, sb
    torch.cuda.empty_cache()

    m_p, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_p.load_state_dict(torch.load(release_dir / "plinius_p3b_stos_fs4.pt", map_location="cpu", weights_only=False)["stos_state"], strict=True)
    m_p.eval()
    _, rv = evaluate_stos_with_tta(m_p, sm, val_224_core, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["p224"] = rv["logits"]
    del m_p
    torch.cuda.empty_cache()

    for tag, fn_pt, n_blk in [("d3s1", "plinius_dino_9p6um_v3_s1.pt", 3), ("d2", "plinius_dino_9p6um_v2.pt", 2), ("d3s3", "plinius_dino_9p6um_v3_s3.pt", 3)]:
        ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
        md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=n_blk).to(device)
        md.load_state_dict(torch.load(release_dir / fn_pt, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
        md.eval()
        _, rv = evaluate_plinius_dino_v2(md, val_128_core, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mv[tag] = rv["logits"]
        del md, ld
        torch.cuda.empty_cache()

    lg_v5 = 0.32 * mv["d3s1"] + 0.13 * mv["d2"] + 0.10 * mv["d3s3"] + 0.15 * mv["h160"] + 0.15 * mv["h224"] + 0.15 * mv["p224"]
    lg_vit_ens = 0.50 * mv["d3s1"] + 0.25 * mv["d2"] + 0.25 * mv["d3s3"]

    bench = {
        "B0_official_stos": _detailed_eval(mv["b0"], rv_b0["y"], rv_b0["cls"], rv_b0["scroll"]),
        "Single_HiRes_224": _detailed_eval(mv["h224"], rv_b0["y"], rv_b0["cls"], rv_b0["scroll"]),
        "Single_P3B_224": _detailed_eval(mv["p224"], rv_b0["y"], rv_b0["cls"], rv_b0["scroll"]),
        "ViT_Only_Ensemble_128": _detailed_eval(lg_vit_ens, rv_b0["y"], rv_b0["cls"], rv_b0["scroll"]),
        "Plinius_3D_v5_MultiScale_B": _detailed_eval(lg_v5, rv_b0["y"], rv_b0["cls"], rv_b0["scroll"]),
    }
    (out_dir / "NATIVE_113_116KEV_V2_BASELINE_BENCH.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("\n=== LOCKED UNSEEN CLEAN NATIVE 113/116 keV v2 BENCHMARK (PHerc0814 + PHerc0009B + PHerc0841, 8x TTA) ===")
    for name, res in bench.items():
        ps = res["per_scroll"]
        ab = (res.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        pstr = " | ".join(f"{k}(AP={ps[k]['ap']:.3f},AUC={ps[k]['roc_auc']:.3f})" for k in sorted(ps))
        print(f"  {name:28s} | MEAN AP={res['equal_parent_ap']:.4f} AUC={res['equal_parent_auc']:.4f} FPR={res['no_ink_fpr_at_05']:.4f} FPR@80R={res.get('fpr_at_80_recall')} bleed={ab} | {pstr}")
    print(f"\n=== PHASE 8A COMPLETE ({time.time()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
