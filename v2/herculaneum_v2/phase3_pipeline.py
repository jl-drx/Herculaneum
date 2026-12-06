"""Phase 3 Track B Frontier Pipeline: Multi-Scroll Scale-Up + Anti-Bleed + Point-Level DinoStos-3D v3 + 8x TTA.

Scientifically grounded directly in Phase 2 / 2B / 2C findings:
- Official frozen `stos` collapses at 9.6 um (0.4873 AP / 0.4937 AUC).
- 48-symmetry 3D cube aug + EMA cures overfitting and slashes blank-papyrus FPR (0.0777 -> 0.0426).
- DINOVOL-8um `PointDenseHead` (raw [0,1] CT, zero z-score!) hits 0.7920 AUC from a single linear layer
  and boosts BOTH AP, AUC, and blank-papyrus FPR simultaneously when fused with `stos`.

Phase 3 upgrades:
1. Spatially stratified 300+ crop dataset across all 6 scrolls (cached as a single .tar in Drive)
   including explicit held-out PHerc1667 verso/recto Z-band for quantitative anti-bleed evaluation.
2. Arm P3-A: 1,200-step EMA + 48-sym cube aug + active anti-bleed `stos` trained on all 4 train scrolls.
3. 8x 3D Flip Test-Time Augmentation (TTA) evaluator for unseen scrolls (PHerc0814, PHerc0009B) + anti-bleed.
4. Arm P3-B (DinoStos-3D v3): Point-level fusion of P3-A `stos` (48-d) + DINOVOL-8um PointDenseHead
   (raw [0,1] CT: ink_32 + dense_64 + trunk_384 + tokens_480 = 960-d) with strong regularization + TTA.
5. Before-vs-After visual MIP comparison on fresh unsegmented scroll PHerc0483B (Nov 24 scan).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import io
import json
from pathlib import Path
import random
import tarfile
import time
from typing import Any

from .colab_runtime import AtomicCheckpointManager
from .dinostos import anti_bleed_penalty
from .dinovol_loader import LoadedDinovol, extract_dinovol_point_features, load_dinovol_backbone
from .leakage_guard import LeakageGuard
from .metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from .stos_runner import infer_stos_bbox, load_stos_model_module, open_s3_zarr_array
from .train_dinostos import (
    DEFAULT_TRAIN_SCROLLS,
    DEFAULT_VAL_SCROLLS,
    LABEL_TO_CLASS,
    STOS_SCROLL_VOLUMES_2P4UM,
    CropSample,
    _augment_3d_crop,
    _points_to_f32_array,
    _sample_field_batch,
    vectorized_leakage_audit,
)

# All 8 axis-flip reflection flags (fz, fy, fx) for 8x 3D Test-Time Augmentation
FLIP_COMBINATIONS_8X: tuple[tuple[bool, bool, bool], ...] = (
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (True, True, True),
)


def _spatially_stratified_anchors(
    pts_l2: Any,
    cls_all: Any,
    n_crops: int,
    rng: random.Random,
    *,
    cell_size: int = 48,
    ink_ratio: float = 0.65,
    off_recto_ratio: float = 0.15,
) -> list[int]:
    """Select diverse spatial anchor indices spread across unique 3D grid cells."""
    import numpy as np  # type: ignore

    def _pick_from_indices(indices: Any, k: int) -> list[int]:
        if indices.size == 0 or k <= 0:
            return []
        coords = np.floor(pts_l2[indices] / float(cell_size)).astype(np.int32)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for idx, c in zip(indices.tolist(), coords.tolist()):
            buckets.setdefault((c[0], c[1], c[2]), []).append(idx)
        keys = list(buckets.keys())
        rng.shuffle(keys)
        picked: list[int] = []
        # Round-robin across spatial cells so every region of the scroll is covered
        while len(picked) < k:
            progressed = False
            for key in keys:
                if len(picked) >= k:
                    break
                pool = buckets[key]
                if pool:
                    picked.append(rng.choice(pool))
                    progressed = True
            if not progressed:
                break
        return picked

    ink_idx = np.where(cls_all == 1)[0]
    off_idx = np.where(cls_all >= 2)[0]
    no_ink_idx = np.where(cls_all == 0)[0]

    n_ink = int(round(n_crops * ink_ratio))
    n_off = int(round(n_crops * off_recto_ratio)) if off_idx.size > 0 else 0
    n_neg = max(0, n_crops - n_ink - n_off)

    chosen = []
    chosen.extend(_pick_from_indices(ink_idx, n_ink))
    chosen.extend(_pick_from_indices(off_idx, n_off))
    chosen.extend(_pick_from_indices(no_ink_idx, n_neg))
    if len(chosen) < n_crops and cls_all.size > 0:
        chosen.extend(rng.choices(range(int(cls_all.size)), k=n_crops - len(chosen)))
    return chosen[:n_crops]


def materialize_phase3_dataset(
    parquet_path: str | Path,
    cache_dir: str | Path,
    drive_tar_path: str | Path | None = None,
    *,
    train_counts: dict[str, int] | None = None,
    val_counts: dict[str, int] | None = None,
    bleed_val_crops: int = 16,
    crop_side: int = 128,
    seed: int = 101,
    max_workers: int = 8,
) -> dict[str, list[CropSample]]:
    """Materialize a spatially stratified Phase 3 dataset with a held-out anti-bleed split.

    For PHerc1667 (the only scroll with verso/verso_fibre/air scribbles), reserves the
    highest 15% of labeled Z coordinates (with a 160-voxel buffer at level-2 = 640 voxels at L0)
    exclusively for ``val_bleed`` so anti-bleed generalization is measured with zero spatial overlap.
    """
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    if train_counts is None:
        train_counts = {
            "PHerc1667": 96,
            "PHerc0139": 72,
            "PHercParis4": 72,
            "PHerc0500P2": 16,
        }
    if val_counts is None:
        val_counts = {
            "PHerc0814": 24,
            "PHerc0009B": 24,
        }

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    index_path = cache_root / f"phase3_index_s{seed}.json"

    # Instant 5-second restore from single-file Drive tar archive if present
    if not index_path.exists() and drive_tar_path is not None:
        tar_p = Path(drive_tar_path)
        if tar_p.exists():
            print(f"[phase3] Restoring crop archive from {tar_p} ...")
            t_r = time.time()
            with tarfile.open(tar_p, "r") as tf:
                tf.extractall(cache_root)
            print(f"[phase3] Restored in {time.time()-t_r:.1f}s")

    if index_path.exists():
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: [CropSample(**item) for item in items] for k, items in raw.items()}

    # Gate 1 Zero-Leakage Guard audit
    guard = LeakageGuard(safety_margin_voxels=256)
    audit = vectorized_leakage_audit(parquet_path, guard)
    if audit["blocked"] > 0:
        raise RuntimeError(f"LeakageGuard blocked {audit['blocked']} scribbles in {parquet_path}")

    df = pd.read_parquet(parquet_path)
    rng = random.Random(seed)
    all_scrolls = list(dict.fromkeys(list(train_counts.keys()) + list(val_counts.keys())))

    per_scroll_pts: dict[str, tuple[Any, Any]] = {}
    for sc in all_scrolls:
        sub = df[df["scroll"] == sc]
        pts_list, cls_list = [], []
        for lbl, pts in zip(sub["label"], sub["points_zyx"]):
            cid = LABEL_TO_CLASS.get(str(lbl))
            if cid is None:
                continue
            arr = _points_to_f32_array(pts)
            if arr.shape[0] == 0:
                continue
            pts_l2 = arr / 4.0
            pts_list.append(pts_l2)
            cls_list.append(np.full((pts_l2.shape[0],), cid, dtype=np.int16))
        if pts_list:
            per_scroll_pts[sc] = (np.concatenate(pts_list, axis=0), np.concatenate(cls_list, axis=0))

    # Spatial Z-split on PHerc1667 for strictly disjoint anti-bleed validation
    ph1667_train_z_max = float("inf")
    ph1667_bleed_z_min = float("inf")
    if "PHerc1667" in per_scroll_pts and bleed_val_crops > 0:
        p1667, c1667 = per_scroll_pts["PHerc1667"]
        off_z = p1667[c1667 >= 2, 0]
        if off_z.size > 0:
            z_cut = float(np.quantile(off_z, 0.85))
            # Leave a full crop_side + 32 voxel gap so train and bleed_val boxes NEVER overlap
            ph1667_bleed_z_min = z_cut
            ph1667_train_z_max = z_cut - float(crop_side + 32)
            print(
                f"[phase3] PHerc1667 anti-bleed Z split (level-2): train z <= {ph1667_train_z_max:.1f}, "
                f"val_bleed z >= {ph1667_bleed_z_min:.1f}"
            )

    tasks: list[tuple[str, str, int, tuple[int, int, int], float]] = []

    # Train tasks
    for sc, n_crops in train_counts.items():
        if sc not in per_scroll_pts or sc not in STOS_SCROLL_VOLUMES_2P4UM:
            continue
        _, spacing_um = STOS_SCROLL_VOLUMES_2P4UM[sc]
        pts_all, cls_all = per_scroll_pts[sc]
        if sc == "PHerc1667" and ph1667_train_z_max < float("inf"):
            keep = pts_all[:, 0] <= ph1667_train_z_max
            pts_use, cls_use = pts_all[keep], cls_all[keep]
        else:
            pts_use, cls_use = pts_all, cls_all
        chosen = _spatially_stratified_anchors(pts_use, cls_use, n_crops, rng, ink_ratio=0.60, off_recto_ratio=0.20)
        for k, idx in enumerate(chosen):
            cz, cy, cx = pts_use[idx]
            jitter = [rng.randint(-24, 24) for _ in range(3)]
            oz = max(0, int(round(cz)) - crop_side // 2 + jitter[0])
            if sc == "PHerc1667" and ph1667_train_z_max < float("inf"):
                oz = min(oz, max(0, int(ph1667_train_z_max) - crop_side))
            oy = max(0, int(round(cy)) - crop_side // 2 + jitter[1])
            ox = max(0, int(round(cx)) - crop_side // 2 + jitter[2])
            tasks.append(("train", sc, k, (oz, oy, ox), spacing_um))

    # Held-out unseen-scroll validation tasks
    for sc, n_crops in val_counts.items():
        if sc not in per_scroll_pts or sc not in STOS_SCROLL_VOLUMES_2P4UM:
            continue
        _, spacing_um = STOS_SCROLL_VOLUMES_2P4UM[sc]
        pts_all, cls_all = per_scroll_pts[sc]
        chosen = _spatially_stratified_anchors(pts_all, cls_all, n_crops, rng, ink_ratio=0.65, off_recto_ratio=0.0)
        for k, idx in enumerate(chosen):
            cz, cy, cx = pts_all[idx]
            oz = max(0, int(round(cz)) - crop_side // 2)
            oy = max(0, int(round(cy)) - crop_side // 2)
            ox = max(0, int(round(cx)) - crop_side // 2)
            tasks.append(("val", sc, k, (oz, oy, ox), spacing_um))

    # Held-out PHerc1667 spatial-disjoint anti-bleed validation tasks
    if "PHerc1667" in per_scroll_pts and bleed_val_crops > 0 and ph1667_bleed_z_min < float("inf"):
        _, spacing_um = STOS_SCROLL_VOLUMES_2P4UM["PHerc1667"]
        p1667, c1667 = per_scroll_pts["PHerc1667"]
        keep = p1667[:, 0] >= ph1667_bleed_z_min
        pts_b, cls_b = p1667[keep], c1667[keep]
        chosen = _spatially_stratified_anchors(pts_b, cls_b, bleed_val_crops, rng, ink_ratio=0.50, off_recto_ratio=0.40)
        for k, idx in enumerate(chosen):
            cz, cy, cx = pts_b[idx]
            oz = max(int(ph1667_bleed_z_min), int(round(cz)) - crop_side // 2)
            oy = max(0, int(round(cy)) - crop_side // 2)
            ox = max(0, int(round(cx)) - crop_side // 2)
            tasks.append(("val_bleed", "PHerc1667", k, (oz, oy, ox), spacing_um))

    zarr_handles = {
        sc: open_s3_zarr_array(STOS_SCROLL_VOLUMES_2P4UM[sc][0], resolution=2)
        for sc in all_scrolls
        if sc in STOS_SCROLL_VOLUMES_2P4UM
    }

    def _fetch_one(task: tuple[str, str, int, tuple[int, int, int], float]) -> tuple[str, CropSample] | None:
        split, sc, k, (oz, oy, ox), spacing_um = task
        arr = zarr_handles[sc]
        Z, Y, X = (int(v) for v in arr.shape)
        oz = min(max(0, oz), max(0, Z - crop_side))
        oy = min(max(0, oy), max(0, Y - crop_side))
        ox = min(max(0, ox), max(0, X - crop_side))

        pts_all, cls_all = per_scroll_pts[sc]
        in_box = (
            (pts_all[:, 0] >= oz + 2) & (pts_all[:, 0] < oz + crop_side - 2)
            & (pts_all[:, 1] >= oy + 2) & (pts_all[:, 1] < oy + crop_side - 2)
            & (pts_all[:, 2] >= ox + 2) & (pts_all[:, 2] < ox + crop_side - 2)
        )
        if not np.any(in_box):
            return None

        local_pts = (pts_all[in_box] - np.array([oz, oy, ox], dtype=np.float32)).astype(np.float32)
        local_cls = cls_all[in_box].astype(np.int16)

        vox = np.floor(local_pts).astype(np.int32)
        keys = vox[:, 0] * (crop_side * crop_side) + vox[:, 1] * crop_side + vox[:, 2]
        _, uniq_idx = np.unique(keys, return_index=True)
        local_pts = local_pts[uniq_idx]
        local_cls = local_cls[uniq_idx]

        ct_u8 = np.asarray(arr[oz : oz + crop_side, oy : oy + crop_side, ox : ox + crop_side], dtype=np.uint8)
        if ct_u8.shape != (crop_side, crop_side, crop_side):
            pad = [(0, crop_side - s) for s in ct_u8.shape]
            ct_u8 = np.pad(ct_u8, pad, mode="constant")

        out_path = cache_root / f"p3_{split}_{sc}_{k:03d}_z{oz}_y{oy}_x{ox}.npz"
        np.savez_compressed(out_path, ct_u8=ct_u8, pts_zyx=local_pts, cls_id=local_cls)
        sample = CropSample(
            scroll=sc,
            spacing_um=spacing_um,
            crop_path=str(out_path),
            n_pos=int((local_cls == 1).sum()),
            n_neg=int((local_cls != 1).sum()),
            n_off_recto=int((local_cls >= 2).sum()),
        )
        return split, sample

    t0 = time.time()
    result: dict[str, list[CropSample]] = {"train": [], "val": [], "val_bleed": []}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_fetch_one, tasks):
            if res is not None:
                sp, sample = res
                result[sp].append(sample)

    index_path.write_text(
        json.dumps({k: [asdict(s) for s in v] for k, v in result.items()}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[phase3] Materialized train={len(result['train'])}, val={len(result['val'])}, "
        f"val_bleed={len(result['val_bleed'])} in {time.time()-t0:.1f}s"
    )

    if drive_tar_path is not None:
        tar_p = Path(drive_tar_path)
        tar_p.parent.mkdir(parents=True, exist_ok=True)
        if not tar_p.exists():
            print(f"[phase3] Archiving crop cache to {tar_p} ...")
            tmp_tar = tar_p.with_suffix(".tar.tmp")
            with tarfile.open(tmp_tar, "w") as tf:
                for p in sorted(cache_root.iterdir()):
                    tf.add(p, arcname=p.name)
            tmp_tar.replace(tar_p)
            print(f"[phase3] Archive saved ({tar_p.stat().st_size / 1e6:.1f} MB)")

    return result


def evaluate_stos_with_tta(
    stos_model: Any,
    sm: Any,
    samples: list[CropSample],
    *,
    device: Any,
    amp_dtype: Any = None,
    use_8x_tta: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a stos model with optional 8x 3D reflection TTA and return (metrics, raw_arrays)."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    stos_model.eval()
    flips = FLIP_COMBINATIONS_8X if use_8x_tta else ((False, False, False),)
    use_amp = (amp_dtype is not None) and (device.type == "cuda")

    per_scroll_probs: dict[str, list[float]] = {}
    per_scroll_labels: dict[str, list[int]] = {}
    no_ink_probs: list[float] = []
    recto_ink_probs: list[float] = []
    off_recto_probs: list[float] = []
    all_logits: list[Any] = []
    all_feats: list[Any] = []
    all_y: list[Any] = []
    all_cls: list[Any] = []
    all_sc: list[str] = []

    t0 = time.time()
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8 = d["ct_u8"]
            pts_np = d["pts_zyx"]
            cls_np = d["cls_id"]
            if pts_np.shape[0] == 0:
                continue

            side = ct_u8.shape[0]
            ct_base = ct_u8.astype(np.float32) / 255.0
            val_base = ct_u8 > 0
            sp_t = torch.tensor([s.spacing_um], dtype=torch.float32, device=device)

            logits_acc = None
            feats_acc = None
            for fz, fy, fx in flips:
                ct_f = ct_base
                val_f = val_base
                pts_f = pts_np.copy()
                for axis, do_flip in enumerate((fz, fy, fx)):
                    if do_flip:
                        ct_f = np.flip(ct_f, axis=axis)
                        val_f = np.flip(val_f, axis=axis)
                        pts_f[:, axis] = (side - 1.0) - pts_f[:, axis]
                ct_t = torch.from_numpy(ct_f.copy()).unsqueeze(0).to(device)
                val_t = torch.from_numpy(val_f.copy()).unsqueeze(0).to(device)
                pts_t = torch.from_numpy(pts_f).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    field = stos_model(ct_t, val_t, sp_t)
                    qf = sm.sample_field(field[0], pts_t, stos_model.config.field_stride)
                    lg = sm.ink_logits(stos_model.ink, qf)
                logits_acc = lg.float() if logits_acc is None else (logits_acc + lg.float())
                feats_acc = qf.float() if feats_acc is None else (feats_acc + qf.float())

            logits_mean = logits_acc / float(len(flips))
            feats_mean = feats_acc / float(len(flips))
            probs = torch.sigmoid(logits_mean).cpu().numpy()

            labels_bin = (cls_np == 1).astype(np.int32)
            per_scroll_probs.setdefault(s.scroll, []).extend(probs.tolist())
            per_scroll_labels.setdefault(s.scroll, []).extend(labels_bin.tolist())
            no_ink_probs.extend(probs[cls_np == 0].tolist())
            recto_ink_probs.extend(probs[cls_np == 1].tolist())
            off_recto_probs.extend(probs[cls_np >= 2].tolist())

            all_logits.append(logits_mean.cpu().numpy())
            all_feats.append(feats_mean.cpu().numpy())
            all_y.append(labels_bin)
            all_cls.append(cls_np.astype(np.int16))
            all_sc.extend([s.scroll] * len(cls_np))

    regions = [
        evaluate_region(sc, f"{sc}_9um", per_scroll_probs[sc], per_scroll_labels[sc])
        for sc in sorted(per_scroll_probs)
    ]
    summary = equal_parent_summary(regions)
    summary["eval_seconds"] = round(time.time() - t0, 2)
    summary["tta_views"] = len(flips)
    summary["no_ink_fpr_at_05"] = blank_papyrus_fpr(no_ink_probs, threshold=0.5) if no_ink_probs else None
    summary["anti_bleed"] = (
        anti_bleed_ratio(recto_ink_probs, off_recto_probs) if (recto_ink_probs and off_recto_probs) else None
    )
    if recto_ink_probs and no_ink_probs:
        th80, fpr80 = fpr_at_fixed_recall(recto_ink_probs, no_ink_probs, target_recall=0.80)
        summary["fpr_at_80_recall"] = round(float(fpr80), 4)
        summary["thresh_at_80_recall"] = round(float(th80), 4)

    raw = {
        "logits": np.concatenate(all_logits, axis=0) if all_logits else np.empty((0,), dtype=np.float32),
        "feats": np.concatenate(all_feats, axis=0) if all_feats else np.empty((0, 48), dtype=np.float32),
        "y": np.concatenate(all_y, axis=0) if all_y else np.empty((0,), dtype=np.int32),
        "cls": np.concatenate(all_cls, axis=0) if all_cls else np.empty((0,), dtype=np.int16),
        "scroll": np.asarray(all_sc),
    }
    return summary, raw


def train_phase3_stos(
    *,
    arm_name: str,
    stos_ckpt: str | Path,
    train_samples: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: str | Path,
    steps: int = 1000,
    eval_every: int = 200,
    batch_size: int = 4,
    lr: float = 1.0e-4,
    weight_decay: float = 1.0e-2,
    ema_decay: float = 0.99,
    anti_bleed_weight: float = 0.20,
    precision: str = "bfloat16",
    seed: int = 101,
    villa_root: str | Path = "/content/villa",
    wandb_project: str | None = "herculaneum-v2-3d-ink",
) -> dict[str, Any]:
    """Train Arm P3-A: Scaled-up EMA + 48-sym cube aug + active anti-bleed stos on 256+ crops."""
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"

    sm = load_stos_model_module(villa_root)
    stos_model, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)

    run_dir = Path(out_dir) / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    wb_run = None
    if wandb_project:
        try:
            import os, wandb  # type: ignore

            if os.environ.get("WANDB_API_KEY"):
                wb_run = wandb.init(
                    project=wandb_project,
                    name=arm_name,
                    config={
                        "arm_name": arm_name,
                        "steps": steps,
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "ema_decay": ema_decay,
                        "anti_bleed_weight": anti_bleed_weight,
                        "n_train_crops": len(train_samples),
                        "n_val_crops": len(val_samples),
                        "n_val_bleed_crops": len(val_bleed_samples),
                        "seed": seed,
                    },
                    reinit="finish_previous",
                )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    # Pre-load all training crops into High-RAM host memory (256 crops * 2MB = ~512 MB!)
    ram_crops = []
    scroll_buckets: dict[str, list[int]] = {}
    for idx, s in enumerate(train_samples):
        d = np.load(s.crop_path)
        ram_crops.append((s.scroll, s.spacing_um, d["ct_u8"], d["pts_zyx"], d["cls_id"]))
        scroll_buckets.setdefault(s.scroll, []).append(idx)
    scroll_names = sorted(scroll_buckets.keys())

    # Balanced scroll sampling (equal probability per scroll prevents PHerc1667 dominance!)
    def _sample_balanced_batch(k: int) -> list[Any]:
        out = []
        for _ in range(k):
            sc = random.choice(scroll_names)
            out.append(ram_crops[random.choice(scroll_buckets[sc])])
        return out

    opt = torch.optim.AdamW(stos_model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = max(20, steps // 20)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1.0, float(steps - warmup))
        import math

        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema_state = {k: v.detach().clone() for k, v in stos_model.state_dict().items()}

    def _eval_ema(use_8x_tta: bool = False) -> tuple[dict[str, Any], dict[str, Any] | None]:
        orig = {k: v.detach().clone() for k, v in stos_model.state_dict().items()}
        stos_model.load_state_dict(ema_state, strict=True)
        try:
            val_m, _ = evaluate_stos_with_tta(
                stos_model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x_tta
            )
            bleed_m = None
            if val_bleed_samples:
                bleed_m, _ = evaluate_stos_with_tta(
                    stos_model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=False
                )
            return val_m, bleed_m
        finally:
            stos_model.load_state_dict(orig, strict=True)

    best_ap = 0.0
    history = []
    t0 = time.time()

    step0_val, step0_bleed = _eval_ema(use_8x_tta=False)
    print(
        f"[{arm_name}] step=0 | unseen_AP={step0_val['equal_parent_ap']:.4f} | AUC={step0_val['equal_parent_auc']:.4f} | "
        f"no_ink_FPR={step0_val['no_ink_fpr_at_05']:.4f} | "
        f"bleed_ratio={(step0_bleed or {}).get('anti_bleed', {}).get('recto_to_neighbor_ratio') if step0_bleed and step0_bleed.get('anti_bleed') else None}"
    )

    for step in range(1, steps + 1):
        stos_model.train()
        batch_items = _sample_balanced_batch(batch_size)
        cts, vals, sps, pts_list, y_list, off_list = [], [], [], [], [], []
        for _, sp_um, ct_u8, pts_np, cls_np in batch_items:
            ct_aug, val_m, pts_c = _augment_3d_crop(ct_u8, pts_np, full_cube_symmetry=True)
            pos_i = np.where(cls_np == 1)[0]
            neg_i = np.where(cls_np == 0)[0]
            off_i = np.where(cls_np >= 2)[0]
            sel = []
            if pos_i.size > 0:
                sel.append(np.random.choice(pos_i, size=min(256, pos_i.size), replace=False))
            if neg_i.size > 0:
                sel.append(np.random.choice(neg_i, size=min(192, neg_i.size), replace=False))
            if off_i.size > 0:
                sel.append(np.random.choice(off_i, size=min(128, off_i.size), replace=False))
            if not sel:
                continue
            idx = np.concatenate(sel)
            cts.append(ct_aug)
            vals.append(val_m)
            sps.append(sp_um)
            pts_list.append(torch.from_numpy(pts_c[idx]).to(device))
            y_list.append(torch.from_numpy((cls_np[idx] == 1).astype(np.float32)).to(device))
            off_list.append(torch.from_numpy(cls_np[idx] >= 2).to(device))

        if not cts:
            continue

        ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
        val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
        sp_t = torch.tensor(sps, dtype=torch.float32, device=device)
        y_t = torch.cat(y_list, dim=0)
        off_t = torch.cat(off_list, dim=0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            field = stos_model(ct_t, val_t, sp_t)
            q_feat = _sample_field_batch(sm, field, pts_list, stos_model.config.field_stride)
            logits = sm.ink_logits(stos_model.ink, q_feat)
            n_pos_q = y_t.sum().clamp(min=1.0)
            n_neg_q = (1.0 - y_t).sum().clamp(min=1.0)
            pos_weight = (n_neg_q / n_pos_q).clamp(max=4.0)
            loss_bce = F.binary_cross_entropy_with_logits(logits, y_t, pos_weight=pos_weight)
            loss_bleed = anti_bleed_penalty(logits, off_t, margin=-2.5)
            loss = loss_bce + anti_bleed_weight * loss_bleed

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stos_model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            for k, v in stos_model.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v)

        if step % 100 == 0:
            cur_lr = opt.param_groups[0]["lr"]
            print(
                f"[{arm_name}] step={step}/{steps} | loss={loss.item():.4f} "
                f"(bce={loss_bce.item():.4f}, bleed={loss_bleed.item():.4f}) | lr={cur_lr:.2e} | elapsed={time.time()-t0:.1f}s"
            )
            if wb_run:
                wb_run.log({"step": step, "train/loss": float(loss.item()), "train/bce": float(loss_bce.item()), "train/bleed": float(loss_bleed.item()), "train/lr": cur_lr})

        if step % eval_every == 0 or step == steps:
            val_m, bleed_m = _eval_ema(use_8x_tta=False)
            val_ap = float(val_m["equal_parent_ap"] or 0.0)
            bleed_r = (bleed_m or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if bleed_m and bleed_m.get("anti_bleed") else None
            history.append({"step": step, "val": val_m, "val_bleed": bleed_m})
            print(
                f"[{arm_name}] EVAL step={step} | unseen_AP={val_ap:.4f} | AUC={val_m['equal_parent_auc']:.4f} | "
                f"no_ink_FPR={val_m['no_ink_fpr_at_05']:.4f} | FPR@80R={val_m.get('fpr_at_80_recall')} | bleed_ratio={bleed_r}"
            )
            if wb_run:
                wb_run.log({
                    "step": step,
                    "val/equal_parent_ap": val_ap,
                    "val/equal_parent_auc": val_m["equal_parent_auc"],
                    "val/no_ink_fpr": val_m["no_ink_fpr_at_05"],
                    "val/fpr_at_80_recall": val_m.get("fpr_at_80_recall"),
                    "val/bleed_ratio": bleed_r,
                })
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "arm": arm_name,
                    "stos_state": ema_state,
                    "stos_settings": asdict(stos_model.config),
                    "val_metrics": val_m,
                    "val_bleed_metrics": bleed_m,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=val_ap, higher_is_better=True)
            if val_ap > best_ap:
                best_ap = val_ap

    # Final 8x TTA evaluation on the best saved EMA checkpoint!
    best_pt = run_dir / "best.pt"
    best_ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    stos_model.load_state_dict(best_ck["stos_state"], strict=True)
    val_1x, raw_val_1x = evaluate_stos_with_tta(stos_model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    val_8x, raw_val_8x = evaluate_stos_with_tta(stos_model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    bleed_8x = None
    if val_bleed_samples:
        bleed_8x, _ = evaluate_stos_with_tta(stos_model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    print(
        f"[{arm_name}] BEST CKPT (step={best_ck['step']}) | "
        f"1x_AP={val_1x['equal_parent_ap']:.4f} (AUC={val_1x['equal_parent_auc']:.4f}, FPR={val_1x['no_ink_fpr_at_05']:.4f}) -> "
        f"8x_TTA_AP={val_8x['equal_parent_ap']:.4f} (AUC={val_8x['equal_parent_auc']:.4f}, FPR={val_8x['no_ink_fpr_at_05']:.4f})"
    )

    summary = {
        "arm": arm_name,
        "best_step": int(best_ck["step"]),
        "best_ckpt_path": str(best_pt),
        "step0_val": step0_val,
        "best_val_1x": val_1x,
        "best_val_8x_tta": val_8x,
        "best_val_bleed_8x_tta": bleed_8x,
        "elapsed_seconds": round(time.time() - t0, 1),
        "history": history,
    }
    (run_dir / "METRICS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if wb_run:
        wb_run.log({
            "final/best_1x_ap": val_1x["equal_parent_ap"],
            "final/best_8x_tta_ap": val_8x["equal_parent_ap"],
            "final/best_8x_tta_auc": val_8x["equal_parent_auc"],
            "final/best_8x_tta_no_ink_fpr": val_8x["no_ink_fpr_at_05"],
        })
        wb_run.finish()
    return {"summary": summary, "raw_val_8x": raw_val_8x}


def train_phase3_point_fusion(
    *,
    arm_name: str,
    stos_base_ckpt: str | Path,
    p3a_best_ckpt: str | Path,
    dino_ckpt: str | Path,
    train_samples: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: str | Path,
    precision: str = "bfloat16",
    seed: int = 101,
    villa_root: str | Path = "/content/villa",
) -> dict[str, Any]:
    """Arm P3-B (DinoStos-3D v3): Point-level fusion of P3-A stos (48-d) + DINOVOL PointDenseHead (960-d, [0,1] CT)."""
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from torch import nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16

    sm = load_stos_model_module(villa_root)
    stos_model, _ = sm.load_checkpoint(stos_base_ckpt, weights="teacher", device=device)
    ck = torch.load(p3a_best_ckpt, map_location="cpu", weights_only=False)
    stos_model.load_state_dict(ck["stos_state"], strict=True)
    stos_model.eval()

    dinovol = load_dinovol_backbone(dino_ckpt, device=device, villa_root=villa_root, freeze=True, load_dense_head=True)

    def _extract_joint(samples: list[CropSample], max_pts: int, use_stos_tta: bool = False) -> dict[str, Any]:
        s_logits, s_feats, d_all, y_l, cls_l, sc_l = [], [], [], [], [], []
        flips = FLIP_COMBINATIONS_8X if use_stos_tta else ((False, False, False),)
        with torch.no_grad():
            for s in samples:
                d = np.load(s.crop_path)
                ct_u8 = d["ct_u8"]
                pts_np = d["pts_zyx"]
                cls_np = d["cls_id"]
                if pts_np.shape[0] == 0:
                    continue
                if max_pts and pts_np.shape[0] > max_pts:
                    rng = np.random.default_rng(seed)
                    idx = rng.choice(pts_np.shape[0], size=max_pts, replace=False)
                    pts_np = pts_np[idx]
                    cls_np = cls_np[idx]

                side = ct_u8.shape[0]
                ct_base = ct_u8.astype(np.float32) / 255.0
                val_base = ct_u8 > 0
                sp_t = torch.tensor([s.spacing_um], dtype=torch.float32, device=device)

                lg_acc, qf_acc = None, None
                for fz, fy, fx in flips:
                    ct_f, val_f, pts_f = ct_base, val_base, pts_np.copy()
                    for axis, do_flip in enumerate((fz, fy, fx)):
                        if do_flip:
                            ct_f = np.flip(ct_f, axis=axis)
                            val_f = np.flip(val_f, axis=axis)
                            pts_f[:, axis] = (side - 1.0) - pts_f[:, axis]
                    ct_t = torch.from_numpy(ct_f.copy()).unsqueeze(0).to(device)
                    val_t = torch.from_numpy(val_f.copy()).unsqueeze(0).to(device)
                    pts_t = torch.from_numpy(pts_f).to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        field = stos_model(ct_t, val_t, sp_t)
                        qf = sm.sample_field(field[0], pts_t, stos_model.config.field_stride)
                        lg = sm.ink_logits(stos_model.ink, qf)
                    lg_acc = lg.float() if lg_acc is None else (lg_acc + lg.float())
                    qf_acc = qf.float() if qf_acc is None else (qf_acc + qf.float())

                # DINOVOL PointDenseHead on RAW [0, 1] CT (norm_mode="none" proved best in Phase 2C!)
                ct_raw = torch.from_numpy(ct_base).unsqueeze(0).to(device)
                pts_raw = torch.from_numpy(pts_np).to(device)
                d_res = extract_dinovol_point_features(dinovol, ct_raw, [pts_raw], amp_dtype=amp_dtype, norm_mode="none")
                d_vec = torch.cat([d_res["ink"], d_res["dense"], d_res["trunk"], d_res["tokens"]], dim=-1).float().cpu().numpy()

                s_logits.append((lg_acc / float(len(flips))).cpu().numpy())
                s_feats.append((qf_acc / float(len(flips))).cpu().numpy())
                d_all.append(d_vec)
                y_l.append((cls_np == 1).astype(np.int32))
                cls_l.append(cls_np.astype(np.int16))
                sc_l.extend([s.scroll] * len(cls_np))

        return {
            "stos_logits": np.concatenate(s_logits, axis=0),
            "stos_feats": np.concatenate(s_feats, axis=0),
            "dino_all": np.concatenate(d_all, axis=0),
            "y": np.concatenate(y_l, axis=0),
            "cls": np.concatenate(cls_l, axis=0),
            "scroll": np.asarray(sc_l),
        }

    print(f"[{arm_name}] Extracting joint P3-A stos + DINOVOL PointDenseHead features (raw [0,1] CT)...")
    tr = _extract_joint(train_samples, max_pts=400, use_stos_tta=False)
    va = _extract_joint(val_samples, max_pts=0, use_stos_tta=True)
    vb = _extract_joint(val_bleed_samples, max_pts=0, use_stos_tta=True) if val_bleed_samples else None

    # 1. Train clean linear DINOVOL PointDenseHead ink head on all 256 train crops (scroll-balanced weights)
    Xtr_d = torch.from_numpy(tr["dino_all"]).float().to(device)
    ytr = torch.from_numpy(tr["y"]).float().to(device)
    # Scroll-balanced sample weights so PHerc1667 doesn't dominate linear probe
    sc_tr = tr["scroll"]
    uniq_sc, sc_cnt = np.unique(sc_tr, return_counts=True)
    sc_w_map = {s: float(len(sc_tr)) / (len(uniq_sc) * float(c)) for s, c in zip(uniq_sc.tolist(), sc_cnt.tolist())}
    sample_w = torch.from_numpy(np.asarray([sc_w_map[s] for s in sc_tr.tolist()], dtype=np.float32)).to(device)

    dino_head = nn.Sequential(nn.LayerNorm(Xtr_d.shape[1]), nn.Dropout(0.35), nn.Linear(Xtr_d.shape[1], 1)).to(device)
    opt_d = torch.optim.AdamW(dino_head.parameters(), lr=5e-3, weight_decay=5e-2)
    n_pos = ytr.sum().clamp(min=1.0)
    n_neg = (1.0 - ytr).sum().clamp(min=1.0)
    pos_w = (n_neg / n_pos).clamp(max=4.0)

    for _ in range(500):
        dino_head.train()
        lg = dino_head(Xtr_d).squeeze(-1)
        per_pt = F.binary_cross_entropy_with_logits(lg, ytr, pos_weight=pos_w, reduction="none")
        loss = (per_pt * sample_w).mean()
        opt_d.zero_grad(set_to_none=True)
        loss.backward()
        opt_d.step()

    dino_head.eval()
    with torch.no_grad():
        va_dino_logits = dino_head(torch.from_numpy(va["dino_all"]).float().to(device)).squeeze(-1).cpu().numpy()
        vb_dino_logits = (
            dino_head(torch.from_numpy(vb["dino_all"]).float().to(device)).squeeze(-1).cpu().numpy()
            if vb is not None
            else None
        )

    def _eval_probs(probs: Any, y: Any, cls: Any, sc: Any) -> dict[str, Any]:
        regs = [
            evaluate_region(s, f"{s}_9um", probs[sc == s].tolist(), y[sc == s].tolist())
            for s in sorted(set(sc.tolist()))
        ]
        m = equal_parent_summary(regs)
        no_m = cls == 0
        pos_m = cls == 1
        off_m = cls >= 2
        m["no_ink_fpr_at_05"] = blank_papyrus_fpr(probs[no_m].tolist(), threshold=0.5) if np.any(no_m) else None
        m["anti_bleed"] = anti_bleed_ratio(probs[pos_m].tolist(), probs[off_m].tolist()) if (np.any(pos_m) and np.any(off_m)) else None
        if np.any(pos_m) and np.any(no_m):
            _, fpr80 = fpr_at_fixed_recall(probs[pos_m].tolist(), probs[no_m].tolist(), target_recall=0.80)
            m["fpr_at_80_recall"] = round(float(fpr80), 4)
        return m

    # Evaluate calibrated logit fusion across alpha in [1.0, 0.90, 0.85, 0.80, 0.70, 0.50, 0.0]
    fusion_table: dict[str, Any] = {}
    best_alpha = 1.0
    best_ap = -1.0
    print(f"\n=== [{arm_name}] POINT-LEVEL LOGIT FUSION (P3-A 8x TTA stos + DINOVOL PointDenseHead 960d) ===")
    for alpha in (1.0, 0.90, 0.85, 0.80, 0.70, 0.50, 0.0):
        lg_blend = alpha * va["stos_logits"] + (1.0 - alpha) * va_dino_logits
        p_blend = 1.0 / (1.0 + np.exp(-np.clip(lg_blend, -20.0, 20.0)))
        m_val = _eval_probs(p_blend, va["y"], va["cls"], va["scroll"])
        m_bleed = None
        if vb is not None and vb_dino_logits is not None:
            lg_b = alpha * vb["stos_logits"] + (1.0 - alpha) * vb_dino_logits
            p_b = 1.0 / (1.0 + np.exp(-np.clip(lg_b, -20.0, 20.0)))
            m_bleed = _eval_probs(p_b, vb["y"], vb["cls"], vb["scroll"])
        key = f"alpha_{int(round(alpha * 100))}"
        fusion_table[key] = {"alpha_stos": alpha, "val": m_val, "val_bleed": m_bleed}
        br = (m_bleed or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if m_bleed and m_bleed.get("anti_bleed") else None
        print(
            f"  alpha={alpha:.2f} | unseen_AP={m_val['equal_parent_ap']:.4f} | AUC={m_val['equal_parent_auc']:.4f} | "
            f"no_ink_FPR={m_val['no_ink_fpr_at_05']:.4f} | FPR@80R={m_val.get('fpr_at_80_recall')} | bleed_ratio={br}"
        )
        if float(m_val["equal_parent_ap"] or 0.0) > best_ap:
            best_ap = float(m_val["equal_parent_ap"] or 0.0)
            best_alpha = alpha

    run_dir = Path(out_dir) / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dino_head_state": dino_head.state_dict(),
            "best_alpha_stos": best_alpha,
            "dino_in_dim": int(Xtr_d.shape[1]),
            "norm_mode": "none",
            "p3a_best_ckpt": str(p3a_best_ckpt),
        },
        run_dir / "dinostos_v3_point_head.pt",
    )
    out = {
        "arm": arm_name,
        "best_alpha_stos": best_alpha,
        "best_unseen_ap": best_ap,
        "elapsed_seconds": round(time.time() - t0, 1),
        "fusion_table": fusion_table,
    }
    (run_dir / "METRICS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def render_pherc0483b_before_after(
    *,
    stos_base_ckpt: str | Path,
    p3a_best_ckpt: str | Path,
    out_png: str | Path,
    villa_root: str | Path = "/content/villa",
) -> dict[str, Any]:
    """Run B0 (official frozen stos) vs P3-A (Phase 3 9.6um stos) on fresh scroll PHerc0483B slab 0."""
    import matplotlib.pyplot as plt  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore

    # Same exact Nov 24 PHerc0483B slab 0 (8.64 um, 116 keV) we triaged in Track A
    url = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr"
    arr = open_s3_zarr_array(url, resolution=0)
    Z, Y, X = (int(v) for v in arr.shape)
    z0 = Z // 4
    y0 = max(0, (Y - 768) // 2)
    x0 = max(0, (X - 768) // 2)
    bbox = (z0, y0, x0, z0 + 256, y0 + 768, x0 + 768)
    ct_mid = np.asarray(arr[z0 + 128, y0 : y0 + 768, x0 : x0 + 768], dtype=np.uint8)

    # 1. Official B0
    b0_prob = infer_stos_bbox(
        stos_base_ckpt,
        url,
        bbox,
        voxel_spacing_um=8.64,
        resolution=0,
        output_stride=4,
        batch_size=4,
        precision="bfloat16",
        villa_root=villa_root,
    )

    # 2. Export P3-A EMA weights using the exact schema of stos_base_ckpt
    base_ck = torch.load(stos_base_ckpt, map_location="cpu", weights_only=False)
    p3_ck = torch.load(p3a_best_ckpt, map_location="cpu", weights_only=False)
    exported = dict(base_ck)
    for key in ("teacher", "model", "student"):
        if key in exported:
            exported[key] = p3_ck["stos_state"]
    tmp_ckpt = Path("/content/cache/p3a_stos_export.pt")
    torch.save(exported, tmp_ckpt)

    p3_prob = infer_stos_bbox(
        tmp_ckpt,
        url,
        bbox,
        voxel_spacing_um=8.64,
        resolution=0,
        output_stride=4,
        batch_size=4,
        precision="bfloat16",
        villa_root=villa_root,
    )

    b0_mip = b0_prob.max(axis=0)
    p3_mip = p3_prob.max(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=140)
    axes[0].imshow(ct_mid, cmap="gray")
    axes[0].set_title(f"PHerc0483B CT Mid-Slice (8.64 um, 116 keV)\nz={z0}:{z0+256}")
    axes[1].imshow(b0_mip, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].set_title(
        f"B0 Official Frozen stos (Zero-Shot)\np995={np.quantile(b0_prob, 0.995):.3f} | >=0.5: {100*(b0_prob>=0.5).mean():.2f}%"
    )
    axes[2].imshow(p3_mip, cmap="magma", vmin=0.0, vmax=1.0)
    axes[2].set_title(
        f"Phase 3 Adapted stos (EMA + 48-Sym + Anti-Bleed)\np995={np.quantile(p3_prob, 0.995):.3f} | >=0.5: {100*(p3_prob>=0.5).mean():.2f}%"
    )
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)

    stats = {
        "scroll": "PHerc0483B",
        "slab_bbox_zyx": [z0, y0, x0, z0 + 256, y0 + 768, x0 + 768],
        "b0_p995": float(np.quantile(b0_prob, 0.995)),
        "b0_frac_ge_05": float((b0_prob >= 0.5).mean()),
        "p3_p995": float(np.quantile(p3_prob, 0.995)),
        "p3_frac_ge_05": float((p3_prob >= 0.5).mean()),
        "png_path": str(out_p),
    }
    return stats
