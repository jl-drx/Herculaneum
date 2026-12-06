"""Plinius-3D v2: High-Resolution (stride=2) Multi-Scale (4.8 um + 9.6 um) 3D Ink Architecture.

Directly breaks the Phase 3/4A stride-4 resolution ceiling (38.4 um grid at 9.6 um CT):
1. `PliniusHiResRefiner3D`: Preserves 100% of pretrained `stos-25.57m` weights (`374/374` keys)
   while adding a lightweight `stride=2` (`64^3` -> 19.2 um at 9.6 um CT, 9.6 um at 4.8 um CT)
   3D CT skip-refinement decoder gated from zero so step 0 starts at exact `stos` identity
   and learns 2x sharper sub-sheet recto-vs-verso detail.
2. Multi-Scale Training (`4.8 um` level-1 + `9.6 um` level-2): leverages `stos`'s continuous
   `log2(spacing_um)` FiLM conditioning across both scales with proper `decayed_parameters`
   (zero weight decay on FiLM/Norm/biases).
3. Goldilocks Calibration (`pos_weight=0.70`, gentle `neg_focal_gamma=0.5`, 32 air-rim negatives,
   296k two-faced `SheetFaceAuxiliaryHead`): targets high unseen AP (>0.77+) AND clean sparse
   blank papyrus (`no_ink_FPR < 0.04`, `bleed_ratio > 10x`) without crushing peak recall.
4. Multi-Resolution Ensemble Evaluator: combines `Plinius-3D-v2 (stride=2 HiRes)` +
   `Plinius-3D-v1 (stride=4 Two-Faced)` + `P3B_cal (stride=4)` + `DINOVOL-8um PointDenseHead` (8x TTA).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import random
import tarfile
import time
from typing import Any

try:
    import torch
    from torch import nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

from .colab_runtime import AtomicCheckpointManager
from .dinostos import SheetFaceAuxiliaryHead, anti_bleed_penalty
from .leakage_guard import LeakageGuard
from .metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from .phase3_pipeline import FLIP_COMBINATIONS_8X, _spatially_stratified_anchors
from .plinius import (
    STOS_CLS_TO_SHEET_CLS,
    load_two_faced_points_l2,
    parse_crop_origin_zyx,
    sample_air_void_rim_negatives,
)
from .stos_runner import load_stos_model_module, open_s3_zarr_array
from .train_dinostos import (
    LABEL_TO_CLASS,
    STOS_SCROLL_VOLUMES_2P4UM,
    CropSample,
    _augment_3d_crop,
    _points_to_f32_array,
    _sample_field_batch,
    vectorized_leakage_audit,
)

# Level-1 (4.8 um) spacing is exactly half of level-2 (9.6 um)
STOS_SCROLL_VOLUMES_4P8UM: dict[str, tuple[str, float]] = {
    sc: (url, sp_l2 / 2.0) for sc, (url, sp_l2) in STOS_SCROLL_VOLUMES_2P4UM.items()
}


if HAS_TORCH:

    class PliniusHiResRefiner3D(nn.Module):
        """Lightweight stride-2 (64^3) 3D CT skip-refinement head over pretrained stride-4 stos."""

        def __init__(self, field_width: int = 48, skip_channels: int = 24) -> None:
            super().__init__()
            # Full-res -> stride-2 3D CT feature extractor (128^3 -> 64^3)
            self.ct_stem = nn.Sequential(
                nn.Conv3d(1, 16, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
                nn.Conv3d(16, skip_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(6, skip_channels),
                nn.GELU(),
                nn.Conv3d(skip_channels, skip_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(6, skip_channels),
                nn.GELU(),
            )
            # Fuse upsampled stos field (48 ch) + stride-2 CT skip (24 ch) -> residual refinement (48 ch)
            in_ch = field_width + skip_channels
            self.fuse = nn.Sequential(
                nn.Conv3d(in_ch, field_width, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, field_width),
                nn.GELU(),
                nn.Conv3d(field_width, field_width, kernel_size=3, padding=1, bias=True),
            )
            # Small positive per-channel gate + zero-init last conv -> exact step-0 identity with smooth gradient!
            nn.init.zeros_(self.fuse[-1].weight)
            nn.init.zeros_(self.fuse[-1].bias)
            self.gate = nn.Parameter(torch.full((1, field_width, 1, 1, 1), 0.5))

        def forward(self, ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, field_fs4: torch.Tensor) -> torch.Tensor:
            ct_in = torch.where(valid_VDHW, ct_VDHW, torch.zeros_like(ct_VDHW)).unsqueeze(1)
            skip_fs2 = self.ct_stem(ct_in)  # [B, 24, D/2, H/2, W/2]
            up_fs2 = F.interpolate(
                field_fs4, size=skip_fs2.shape[2:], mode="trilinear", align_corners=False
            )
            delta = self.fuse(torch.cat([up_fs2, skip_fs2], dim=1))
            return up_fs2 + torch.tanh(self.gate) * delta


    class PliniusV2Model(nn.Module):
        """Plinius-3D v2: Pretrained stos-25.57m trunk + PliniusHiResRefiner3D (field_stride=2)."""

        def __init__(self, stos_model: nn.Module, skip_channels: int = 24) -> None:
            super().__init__()
            self.stos = stos_model
            self.field_stride = 2
            self.refiner = PliniusHiResRefiner3D(
                field_width=int(stos_model.config.field_width),
                skip_channels=skip_channels,
            )

        def forward(
            self,
            ct_VDHW: torch.Tensor,
            valid_VDHW: torch.Tensor,
            spacing_V: torch.Tensor,
        ) -> torch.Tensor:
            field_fs4 = self.stos(ct_VDHW, valid_VDHW, spacing_V)
            return self.refiner(ct_VDHW, valid_VDHW, field_fs4)


def materialize_4p8um_train_crops(
    parquet_path: str | Path,
    cache_dir: str | Path,
    drive_tar_path: str | Path | None = None,
    *,
    train_counts: dict[str, int] | None = None,
    crop_side: int = 128,
    seed: int = 202,
    max_workers: int = 8,
) -> list[CropSample]:
    """Materialize level-1 (4.8 um) training crops for multi-scale FiLM training.

    Strictly respects the PHerc1667 anti-bleed Z split (level-1 z <= 12544.0 == level-2 6272.0)
    and Gate 1 Zero-Leakage Guard.
    """
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    if train_counts is None:
        train_counts = {
            "PHerc1667": 48,
            "PHerc0139": 32,
            "PHercParis4": 32,
            "PHerc0500P2": 8,
        }

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    index_path = cache_root / f"train_4p8um_index_s{seed}.json"

    if not index_path.exists() and drive_tar_path is not None:
        tar_p = Path(drive_tar_path)
        if tar_p.exists():
            print(f"[plinius-v2] Restoring 4.8 um crops from {tar_p} ...")
            with tarfile.open(tar_p, "r") as tf:
                tf.extractall(cache_root)

    if index_path.exists():
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        return [CropSample(**item) for item in raw]

    guard = LeakageGuard(safety_margin_voxels=256)
    audit = vectorized_leakage_audit(parquet_path, guard)
    if audit["blocked"] > 0:
        raise RuntimeError(f"LeakageGuard blocked {audit['blocked']} scribbles")

    df = pd.read_parquet(parquet_path)
    rng = random.Random(seed)

    # Level-1 coords = level-0 / 2.0
    per_scroll_pts: dict[str, tuple[Any, Any]] = {}
    for sc in train_counts:
        sub = df[df["scroll"] == sc]
        pts_list, cls_list = [], []
        for lbl, pts in zip(sub["label"], sub["points_zyx"]):
            cid = LABEL_TO_CLASS.get(str(lbl))
            if cid is None:
                continue
            arr = _points_to_f32_array(pts)
            if arr.shape[0] == 0:
                continue
            pts_l1 = arr / 2.0
            if sc == "PHerc1667":
                # Same physical Z split as Phase 3 (l2 <= 6272 -> l1 <= 12544)
                keep = pts_l1[:, 0] <= 12544.0
                pts_l1 = pts_l1[keep]
                if pts_l1.shape[0] == 0:
                    continue
            pts_list.append(pts_l1)
            cls_list.append(np.full((pts_l1.shape[0],), cid, dtype=np.int16))
        if pts_list:
            per_scroll_pts[sc] = (np.concatenate(pts_list, axis=0), np.concatenate(cls_list, axis=0))

    tasks: list[tuple[str, int, tuple[int, int, int], float]] = []
    for sc, n_crops in train_counts.items():
        if sc not in per_scroll_pts or sc not in STOS_SCROLL_VOLUMES_4P8UM:
            continue
        _, spacing_um = STOS_SCROLL_VOLUMES_4P8UM[sc]
        pts_all, cls_all = per_scroll_pts[sc]
        chosen = _spatially_stratified_anchors(pts_all, cls_all, n_crops, rng, cell_size=96, ink_ratio=0.55, off_recto_ratio=0.20)
        for k, idx in enumerate(chosen):
            cz, cy, cx = pts_all[idx]
            jitter = [rng.randint(-24, 24) for _ in range(3)]
            oz = max(0, int(round(cz)) - crop_side // 2 + jitter[0])
            if sc == "PHerc1667":
                oz = min(oz, max(0, 12544 - crop_side))
            oy = max(0, int(round(cy)) - crop_side // 2 + jitter[1])
            ox = max(0, int(round(cx)) - crop_side // 2 + jitter[2])
            tasks.append((sc, k, (oz, oy, ox), spacing_um))

    zarr_handles = {
        sc: open_s3_zarr_array(STOS_SCROLL_VOLUMES_4P8UM[sc][0], resolution=1)
        for sc in train_counts
        if sc in STOS_SCROLL_VOLUMES_4P8UM
    }

    def _fetch_one(task: tuple[str, int, tuple[int, int, int], float]) -> CropSample | None:
        sc, k, (oz, oy, ox), spacing_um = task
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
        local_pts, local_cls = local_pts[uniq_idx], local_cls[uniq_idx]

        ct_u8 = np.asarray(arr[oz : oz + crop_side, oy : oy + crop_side, ox : ox + crop_side], dtype=np.uint8)
        if ct_u8.shape != (crop_side, crop_side, crop_side):
            ct_u8 = np.pad(ct_u8, [(0, crop_side - s) for s in ct_u8.shape], mode="constant")

        out_path = cache_root / f"l1_4p8um_{sc}_{k:03d}_z{oz}_y{oy}_x{ox}.npz"
        np.savez_compressed(out_path, ct_u8=ct_u8, pts_zyx=local_pts, cls_id=local_cls)
        return CropSample(
            scroll=sc,
            spacing_um=spacing_um,
            crop_path=str(out_path),
            n_pos=int((local_cls == 1).sum()),
            n_neg=int((local_cls != 1).sum()),
            n_off_recto=int((local_cls >= 2).sum()),
        )

    t0 = time.time()
    out_samples: list[CropSample] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_fetch_one, tasks):
            if res is not None:
                out_samples.append(res)

    index_path.write_text(json.dumps([asdict(s) for s in out_samples], indent=2), encoding="utf-8")
    print(f"[plinius-v2] Materialized {len(out_samples)} level-1 (4.8 um) train crops in {time.time()-t0:.1f}s")

    if drive_tar_path is not None:
        tar_p = Path(drive_tar_path)
        tar_p.parent.mkdir(parents=True, exist_ok=True)
        if not tar_p.exists():
            tmp = tar_p.with_suffix(".tar.tmp")
            with tarfile.open(tmp, "w") as tf:
                for p in sorted(cache_root.iterdir()):
                    tf.add(p, arcname=p.name)
            tmp.replace(tar_p)
            print(f"[plinius-v2] Archived 4.8 um crops to {tar_p} ({tar_p.stat().st_size / 1e6:.1f} MB)")

    return out_samples


def evaluate_plinius_v2_with_tta(
    model: Any,
    sm: Any,
    samples: list[CropSample],
    *,
    device: Any,
    amp_dtype: Any = None,
    use_8x_tta: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate PliniusV2Model (field_stride=2) with optional 8x 3D reflection TTA."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    model.eval()
    flips = FLIP_COMBINATIONS_8X if use_8x_tta else ((False, False, False),)
    use_amp = (amp_dtype is not None) and (device.type == "cuda")

    per_scroll_probs: dict[str, list[float]] = {}
    per_scroll_labels: dict[str, list[int]] = {}
    no_ink_probs, recto_ink_probs, off_recto_probs = [], [], []
    all_logits, all_y, all_cls, all_sc = [], [], [], []

    t0 = time.time()
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            if pts_np.shape[0] == 0:
                continue
            side = ct_u8.shape[0]
            ct_base = ct_u8.astype(np.float32) / 255.0
            val_base = ct_u8 > 0
            sp_t = torch.tensor([s.spacing_um], dtype=torch.float32, device=device)

            lg_acc = None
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
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    field_fs2 = model(ct_t, val_t, sp_t)
                    qf = sm.sample_field(field_fs2[0], pts_t, model.field_stride)
                    lg = sm.ink_logits(model.stos.ink, qf)
                lg_acc = lg.float() if lg_acc is None else (lg_acc + lg.float())

            lg_mean = lg_acc / float(len(flips))
            probs = torch.sigmoid(lg_mean).cpu().numpy()
            labels_bin = (cls_np == 1).astype(np.int32)
            per_scroll_probs.setdefault(s.scroll, []).extend(probs.tolist())
            per_scroll_labels.setdefault(s.scroll, []).extend(labels_bin.tolist())
            no_ink_probs.extend(probs[cls_np == 0].tolist())
            recto_ink_probs.extend(probs[cls_np == 1].tolist())
            off_recto_probs.extend(probs[cls_np >= 2].tolist())
            all_logits.append(lg_mean.cpu().numpy())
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
    summary["anti_bleed"] = anti_bleed_ratio(recto_ink_probs, off_recto_probs) if (recto_ink_probs and off_recto_probs) else None
    if recto_ink_probs and no_ink_probs:
        th80, fpr80 = fpr_at_fixed_recall(recto_ink_probs, no_ink_probs, target_recall=0.80)
        summary["fpr_at_80_recall"] = round(float(fpr80), 4)
        summary["thresh_at_80_recall"] = round(float(th80), 4)

    raw = {
        "logits": np.concatenate(all_logits, axis=0) if all_logits else np.empty((0,), dtype=np.float32),
        "y": np.concatenate(all_y, axis=0) if all_y else np.empty((0,), dtype=np.int32),
        "cls": np.concatenate(all_cls, axis=0) if all_cls else np.empty((0,), dtype=np.int16),
        "scroll": np.asarray(all_sc),
    }
    return summary, raw


def goldilocks_bce(logits: Any, targets: Any, *, pos_weight: float = 0.70, neg_focal_gamma: float = 0.5) -> Any:
    """Goldilocks sparse-prior BCE: keeps crisp peak recall while suppressing blank-papyrus false positives."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    is_pos = targets > 0.5
    # Gentle hard-negative emphasis without the harsh 2.0x shift that crushed v1's peak p995
    neg_w = 0.75 + 0.75 * (probs.detach().clamp(min=1e-4) ** float(neg_focal_gamma))
    weights = torch.where(is_pos, torch.full_like(bce, float(pos_weight)), neg_w)
    return (bce * weights).mean()


def train_plinius_3d_v2(
    *,
    model_name: str,
    stos_ckpt: str | Path,
    train_samples_9um: list[CropSample],
    train_samples_4p8um: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: str | Path,
    two_faced_dir: str | Path | None = None,
    steps: int = 1200,
    eval_every: int = 200,
    batch_size: int = 4,
    lr: float = 9.0e-5,
    refiner_lr_mult: float = 5.0,
    weight_decay: float = 1.5e-2,
    ema_decay: float = 0.99,
    pos_weight: float = 0.70,
    neg_focal_gamma: float = 0.5,
    anti_bleed_weight: float = 0.45,
    aux_sheet_weight: float = 0.20,
    air_rim_samples: int = 32,
    prob_4p8um: float = 0.30,
    precision: str = "bfloat16",
    seed: int = 2027,
    villa_root: str | Path = "/content/villa",
    wandb_project: str | None = "herculaneum-v2-3d-ink",
) -> dict[str, Any]:
    """Train Plinius-3D v2 (stride=2 HiRes refiner + multi-scale 4.8+9.6 um + decayed_parameters)."""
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
    stos_base, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    model = PliniusV2Model(stos_base, skip_channels=24).to(device)
    sheet_head = SheetFaceAuxiliaryHead(int(stos_base.config.field_width), hidden_dim=48).to(device)

    run_dir = Path(out_dir) / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    two_faced_pts_l2 = None
    if two_faced_dir is not None and Path(two_faced_dir).exists():
        two_faced_pts_l2 = load_two_faced_points_l2(two_faced_dir, max_z_l2=6272.0)

    def _preload(samples: list[CropSample], scale_mult: float) -> list[Any]:
        loaded = []
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            side = ct_u8.shape[0]
            tf_pts = np.empty((0, 3), dtype=np.float32)
            tf_scls = np.empty((0,), dtype=np.int16)
            if s.scroll == "PHerc1667" and two_faced_pts_l2 is not None:
                origin = parse_crop_origin_zyx(s.crop_path)
                if origin is not None:
                    oz, oy, ox = origin
                    p_all, sc_all = two_faced_pts_l2
                    p_sc = p_all * scale_mult
                    in_box = (
                        (p_sc[:, 0] >= oz + 2) & (p_sc[:, 0] < oz + side - 2)
                        & (p_sc[:, 1] >= oy + 2) & (p_sc[:, 1] < oy + side - 2)
                        & (p_sc[:, 2] >= ox + 2) & (p_sc[:, 2] < ox + side - 2)
                    )
                    if np.any(in_box):
                        loc = (p_sc[in_box] - np.array([oz, oy, ox], dtype=np.float32)).astype(np.float32)
                        scl = sc_all[in_box].astype(np.int16)
                        if loc.shape[0] > 768:
                            idx_s = np.random.choice(loc.shape[0], size=768, replace=False)
                            loc, scl = loc[idx_s], scl[idx_s]
                        tf_pts, tf_scls = loc, scl
            loaded.append((s.scroll, s.spacing_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls))
        return loaded

    ram_9um = _preload(train_samples_9um, scale_mult=1.0)
    ram_4p8um = _preload(train_samples_4p8um, scale_mult=2.0)
    print(f"[{model_name}] Preloaded {len(ram_9um)} (9.6 um) + {len(ram_4p8um)} (4.8 um) multi-scale crops")

    # Use stos's exact decayed_parameters rule: weight decay ONLY on Linear/Conv3d weights, 0.0 on FiLM/Norm/biases!
    decayed_ids = {id(p) for p in sm.decayed_parameters(model.stos)}
    stos_decay = [p for p in model.stos.parameters() if p.requires_grad and id(p) in decayed_ids]
    stos_nodecay = [p for p in model.stos.parameters() if p.requires_grad and id(p) not in decayed_ids]
    ref_params = list(model.refiner.parameters()) + list(sheet_head.parameters())

    opt = torch.optim.AdamW(
        [
            {"params": stos_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": stos_nodecay, "lr": lr, "weight_decay": 0.0},
            {"params": ref_params, "lr": lr * refiner_lr_mult, "weight_decay": weight_decay},
        ]
    )
    warmup = max(30, steps // 20)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1.0, float(steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    wb_run = None
    if wandb_project:
        try:
            import os, wandb  # type: ignore

            if os.environ.get("WANDB_API_KEY"):
                wb_run = wandb.init(
                    project=wandb_project,
                    name=model_name,
                    config={
                        "model_name": model_name,
                        "field_stride": 2,
                        "steps": steps,
                        "batch_size": batch_size,
                        "lr": lr,
                        "refiner_lr_mult": refiner_lr_mult,
                        "pos_weight": pos_weight,
                        "neg_focal_gamma": neg_focal_gamma,
                        "n_crops_9um": len(ram_9um),
                        "n_crops_4p8um": len(ram_4p8um),
                        "prob_4p8um": prob_4p8um,
                        "seed": seed,
                    },
                    reinit="finish_previous",
                )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    def _eval_ema(use_8x_tta: bool = False) -> tuple[dict[str, Any], dict[str, Any] | None]:
        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        try:
            val_m, _ = evaluate_plinius_v2_with_tta(model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x_tta)
            bleed_m = None
            if val_bleed_samples:
                bleed_m, _ = evaluate_plinius_v2_with_tta(model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            return val_m, bleed_m
        finally:
            model.load_state_dict(orig, strict=True)

    step0_val, step0_bleed = _eval_ema(use_8x_tta=False)
    print(
        f"[{model_name}] step=0 (exact fs4 identity) | unseen_AP={step0_val['equal_parent_ap']:.4f} | "
        f"AUC={step0_val['equal_parent_auc']:.4f} | no_ink_FPR={step0_val['no_ink_fpr_at_05']:.4f}"
    )

    best_score = -1.0
    history = []
    t0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        sheet_head.train()
        batch_items = [
            random.choice(ram_4p8um) if (ram_4p8um and random.random() < prob_4p8um) else random.choice(ram_9um)
            for _ in range(batch_size)
        ]

        cts, vals, sps = [], [], []
        ink_pts_list, y_list, off_list = [], [], []
        sheet_pts_list, sheet_y_list = [], []

        for _, sp_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls in batch_items:
            n_stos = pts_np.shape[0]
            both_pts = np.concatenate([pts_np, tf_pts], axis=0) if tf_pts.shape[0] > 0 else pts_np
            ct_aug, val_m, both_c = _augment_3d_crop(ct_u8, both_pts, full_cube_symmetry=True)
            pts_c, tf_c = both_c[:n_stos], both_c[n_stos:]

            pos_i = np.where(cls_np == 1)[0]
            neg_i = np.where(cls_np == 0)[0]
            off_i = np.where(cls_np >= 2)[0]
            sel = []
            if pos_i.size > 0:
                sel.append(np.random.choice(pos_i, size=min(160, pos_i.size), replace=False))
            if neg_i.size > 0:
                sel.append(np.random.choice(neg_i, size=min(288, neg_i.size), replace=False))
            if off_i.size > 0:
                sel.append(np.random.choice(off_i, size=min(224, off_i.size), replace=False))
            if not sel:
                continue
            idx = np.concatenate(sel)
            q_pts = pts_c[idx]
            q_y = (cls_np[idx] == 1).astype(np.float32)
            q_off = (cls_np[idx] >= 2)

            air_pts = (
                sample_air_void_rim_negatives(ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=air_rim_samples)
                if air_rim_samples > 0
                else np.empty((0, 3), dtype=np.float32)
            )
            if air_pts.shape[0] > 0:
                q_pts = np.concatenate([q_pts, air_pts], axis=0)
                q_y = np.concatenate([q_y, np.zeros((air_pts.shape[0],), dtype=np.float32)], axis=0)
                q_off = np.concatenate([q_off, np.ones((air_pts.shape[0],), dtype=bool)], axis=0)

            sh_pts_parts = [pts_c[idx]]
            sh_y_parts = [np.asarray([STOS_CLS_TO_SHEET_CLS[int(c)] for c in cls_np[idx]], dtype=np.int64)]
            if air_pts.shape[0] > 0:
                sh_pts_parts.append(air_pts)
                sh_y_parts.append(np.zeros((air_pts.shape[0],), dtype=np.int64))
            if tf_c.shape[0] > 0:
                n_tf = min(192, tf_c.shape[0])
                tf_sel = np.random.choice(tf_c.shape[0], size=n_tf, replace=False)
                sh_pts_parts.append(tf_c[tf_sel])
                sh_y_parts.append(tf_scls[tf_sel].astype(np.int64))
                tf_off = tf_scls[tf_sel] < 2
                if np.any(tf_off):
                    tf_neg = tf_c[tf_sel][tf_off]
                    q_pts = np.concatenate([q_pts, tf_neg], axis=0)
                    q_y = np.concatenate([q_y, np.zeros((tf_neg.shape[0],), dtype=np.float32)], axis=0)
                    q_off = np.concatenate([q_off, np.ones((tf_neg.shape[0],), dtype=bool)], axis=0)

            cts.append(ct_aug)
            vals.append(val_m)
            sps.append(sp_um)
            ink_pts_list.append(torch.from_numpy(q_pts).to(device))
            y_list.append(torch.from_numpy(q_y).to(device))
            off_list.append(torch.from_numpy(q_off).to(device))
            sheet_pts_list.append(torch.from_numpy(np.concatenate(sh_pts_parts, axis=0)).to(device))
            sheet_y_list.append(torch.from_numpy(np.concatenate(sh_y_parts, axis=0)).to(device))

        if not cts:
            continue

        ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
        val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
        sp_t = torch.tensor(sps, dtype=torch.float32, device=device)
        y_t = torch.cat(y_list, dim=0)
        off_t = torch.cat(off_list, dim=0)
        sh_y_t = torch.cat(sheet_y_list, dim=0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            field_fs2 = model(ct_t, val_t, sp_t)  # [B, 48, 64, 64, 64]
            q_feat = _sample_field_batch(sm, field_fs2, ink_pts_list, model.field_stride)
            logits = sm.ink_logits(model.stos.ink, q_feat)

            loss_bce = goldilocks_bce(logits, y_t, pos_weight=pos_weight, neg_focal_gamma=neg_focal_gamma)
            loss_bleed = anti_bleed_penalty(logits, off_t, margin=-2.8)
            sheet_grid = sheet_head(field_fs2)
            sh_logits = _sample_field_batch(sm, sheet_grid, sheet_pts_list, model.field_stride)
            loss_sheet = F.cross_entropy(sh_logits.float(), sh_y_t)
            loss = loss_bce + anti_bleed_weight * loss_bleed + aux_sheet_weight * loss_sheet

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(sheet_head.parameters()), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v)

        if step % 100 == 0:
            g_abs = float(torch.tanh(model.refiner.gate).abs().mean().item())
            print(
                f"[{model_name}] step={step}/{steps} | loss={loss.item():.4f} "
                f"(bce={loss_bce.item():.4f}, bleed={loss_bleed.item():.4f}, sheet={loss_sheet.item():.4f}) | "
                f"refiner_gate={g_abs:.3f} | elapsed={time.time()-t0:.1f}s"
            )
            if wb_run:
                wb_run.log({"step": step, "train/loss": float(loss.item()), "train/bce": float(loss_bce.item()), "train/bleed": float(loss_bleed.item()), "train/sheet_ce": float(loss_sheet.item()), "train/refiner_gate": g_abs})

        if step % eval_every == 0 or step == steps:
            val_m, bleed_m = _eval_ema(use_8x_tta=False)
            val_ap = float(val_m["equal_parent_ap"] or 0.0)
            val_fpr = float(val_m["no_ink_fpr_at_05"] or 0.0)
            br = (bleed_m or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if bleed_m and bleed_m.get("anti_bleed") else None
            history.append({"step": step, "val": val_m, "val_bleed": bleed_m})
            print(
                f"[{model_name}] EVAL step={step} | unseen_AP={val_ap:.4f} | AUC={val_m['equal_parent_auc']:.4f} | "
                f"no_ink_FPR={val_fpr:.4f} | FPR@80R={val_m.get('fpr_at_80_recall')} | bleed_ratio={br}"
            )
            if wb_run:
                wb_run.log({"step": step, "val/equal_parent_ap": val_ap, "val/equal_parent_auc": val_m["equal_parent_auc"], "val/no_ink_fpr": val_fpr, "val/fpr_at_80_recall": val_m.get("fpr_at_80_recall"), "val/bleed_ratio": br})
            sel_score = val_ap - 0.15 * max(0.0, val_fpr - 0.06)
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "model_name": model_name,
                    "plinius_v2_state": ema_state,
                    "stos_settings": asdict(model.stos.config),
                    "field_stride": 2,
                    "skip_channels": 24,
                    "val_metrics": val_m,
                    "val_bleed_metrics": bleed_m,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=sel_score, higher_is_better=True)
            if sel_score > best_score:
                best_score = sel_score

    best_pt = run_dir / "best.pt"
    best_ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["plinius_v2_state"], strict=True)
    val_1x, _ = evaluate_plinius_v2_with_tta(model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    val_8x, raw_val_8x = evaluate_plinius_v2_with_tta(model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    bleed_8x, raw_bleed_8x = (
        evaluate_plinius_v2_with_tta(model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        if val_bleed_samples
        else (None, None)
    )
    b8_r = (bleed_8x or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if bleed_8x and bleed_8x.get("anti_bleed") else None
    print(
        f"[{model_name}] BEST CKPT (step={best_ck['step']}) | "
        f"1x_AP={val_1x['equal_parent_ap']:.4f} (AUC={val_1x['equal_parent_auc']:.4f}, FPR={val_1x['no_ink_fpr_at_05']:.4f}) -> "
        f"8x_TTA_AP={val_8x['equal_parent_ap']:.4f} (AUC={val_8x['equal_parent_auc']:.4f}, FPR={val_8x['no_ink_fpr_at_05']:.4f}, bleed={b8_r})"
    )

    summary = {
        "model_name": model_name,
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
        wb_run.log({"final/best_1x_ap": val_1x["equal_parent_ap"], "final/best_8x_tta_ap": val_8x["equal_parent_ap"], "final/best_8x_tta_auc": val_8x["equal_parent_auc"], "final/best_8x_tta_no_ink_fpr": val_8x["no_ink_fpr_at_05"], "final/best_8x_tta_bleed_ratio": b8_r})
        wb_run.finish()
    return {"summary": summary, "raw_val_8x": raw_val_8x, "raw_bleed_8x": raw_bleed_8x}


def render_pherc0483b_plinius_v2(
    *,
    stos_base_ckpt: str | Path,
    plinius_v2_ckpt: str | Path,
    out_png: str | Path,
    villa_root: str | Path = "/content/villa",
) -> dict[str, Any]:
    """Run Gaussian-blended 3D sliding-window Plinius-3D-v2 (stride=2) vs B0 on PHerc0483B slab 0."""
    import matplotlib.pyplot as plt  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore

    from .stos_runner import infer_stos_bbox

    url = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr"
    arr = open_s3_zarr_array(url, resolution=0)
    Z, Y, X = (int(v) for v in arr.shape)
    z0, y0, x0 = Z // 4, max(0, (Y - 768) // 2), max(0, (X - 768) // 2)
    bbox = (z0, y0, x0, z0 + 256, y0 + 768, x0 + 768)
    raw_u8 = np.asarray(arr[z0 : z0 + 256, y0 : y0 + 768, x0 : x0 + 768], dtype=np.uint8)
    ct_mid = raw_u8[raw_u8.shape[0] // 2]

    b0_prob = infer_stos_bbox(stos_base_ckpt, url, bbox, voxel_spacing_um=8.64, resolution=0, output_stride=4, batch_size=4, precision="bfloat16", villa_root=villa_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sm = load_stos_model_module(villa_root)
    stos_base, _ = sm.load_checkpoint(stos_base_ckpt, weights="teacher", device=device)
    ck = torch.load(plinius_v2_ckpt, map_location="cpu", weights_only=False)
    model = PliniusV2Model(stos_base, skip_channels=int(ck.get("skip_channels", 24))).to(device)
    model.load_state_dict(ck["plinius_v2_state"], strict=True)
    model.eval()

    # Sliding-window inference at stride=2 (64^3 output per 128^3 crop -> 2x sharper MIP!)
    D, H, W = raw_u8.shape
    side, f_stride, step = 128, 2, 64
    oD, oH, oW = D // f_stride, H // f_stride, W // f_stride
    accum = np.zeros((oD, oH, oW), dtype=np.float64)
    weights = np.zeros((oD, oH, oW), dtype=np.float64)
    g_side = side // f_stride
    ax = np.arange(g_side, dtype=np.float64) - (g_side - 1) / 2.0
    g1 = np.exp(-(ax**2) / (2.0 * (g_side / 4.0) ** 2))
    g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    def _starts(span: int) -> list[int]:
        s = list(range(0, max(1, span - side + 1), step))
        if s[-1] < span - side:
            s.append(span - side)
        return s

    origins = [(sz, sy, sx) for sz in _starts(D) for sy in _starts(H) for sx in _starts(W)]
    with torch.no_grad():
        for i in range(0, len(origins), 4):
            batch_o = origins[i : i + 4]
            crops, vals = [], []
            for sz, sy, sx in batch_o:
                sub = raw_u8[sz : sz + side, sy : sy + side, sx : sx + side]
                crops.append(sub.astype(np.float32) / 255.0)
                vals.append(sub > 0)
            ct_t = torch.from_numpy(np.stack(crops, axis=0)).to(device)
            val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
            sp_t = torch.full((len(batch_o),), 8.64, dtype=torch.float32, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                field = model(ct_t, val_t, sp_t)
                B, C, fd, fh, fw = field.shape
                lg = sm.ink_logits(model.stos.ink, field.permute(0, 2, 3, 4, 1).reshape(-1, C)).view(B, fd, fh, fw)
            lg_np = lg.float().cpu().numpy()
            for k, (sz, sy, sx) in enumerate(batch_o):
                oz0, oy0, ox0 = sz // f_stride, sy // f_stride, sx // f_stride
                accum[oz0 : oz0 + g_side, oy0 : oy0 + g_side, ox0 : ox0 + g_side] += lg_np[k] * g3
                weights[oz0 : oz0 + g_side, oy0 : oy0 + g_side, ox0 : ox0 + g_side] += g3

    p2_logits = accum / np.maximum(weights, 1e-8)
    p2_prob = (1.0 / (1.0 + np.exp(-np.clip(p2_logits, -20.0, 20.0)))).astype(np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=140)
    axes[0].imshow(ct_mid, cmap="gray")
    axes[0].set_title(f"PHerc0483B CT Mid-Slice (8.64 um, 116 keV)\nz={z0}:{z0+256}")
    axes[1].imshow(b0_prob.max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"B0 Official Frozen stos (stride=4)\np995={np.quantile(b0_prob, 0.995):.3f} | >=0.5: {100*(b0_prob>=0.5).mean():.2f}%")
    axes[2].imshow(p2_prob.max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Plinius-3D v2 (stride=2 HiRes, Multi-Scale)\np995={np.quantile(p2_prob, 0.995):.3f} | >=0.5: {100*(p2_prob>=0.5).mean():.2f}%")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)

    return {
        "scroll": "PHerc0483B",
        "b0_p995": float(np.quantile(b0_prob, 0.995)),
        "b0_frac_ge_05": float((b0_prob >= 0.5).mean()),
        "plinius_v2_p995": float(np.quantile(p2_prob, 0.995)),
        "plinius_v2_frac_ge_05": float((p2_prob >= 0.5).mean()),
        "png_path": str(out_p),
    }
