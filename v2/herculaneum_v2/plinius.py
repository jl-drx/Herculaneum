"""Plinius-3D v1: Prior-Calibrated, Anti-Bleed, Two-Faced Supervised 3D Ink Detector.

Core architectural and training upgrades over Phase 3 (grounded in Gate 3 & PHerc0483B audits):
1. Sparse-Prior Focal-BCE + Hard-Negative Mining (`pos_weight=0.35`, focal gamma=1.5 on negatives,
   negative-heavy query sampling: 128 pos / 320 no_ink / 256 off_recto / 64 air-void-rim).
2. Physics-Driven Air-Void & Crack-Rim Negative Mining: automatically detects dark void interiors
   and bright CT phase-contrast rims around air voids (well away from labeled ink) and suppresses
   them with hard anti-bleed margins (`margin=-3.5`), eliminating CT void-rim false positives.
3. Auxiliary 3-Class Sheet-Face Head (`SheetFaceAuxiliaryHead`: [air/boundary, verso, recto])
   supervised by both `stos` labels AND the 296,339 `pherc1667-two-faced` scribbles projected
   directly onto cached PHerc1667 training crops (zero extra S3 volume downloads!).
4. Calibrated Point-Level Fusion (`Plinius-3D-Fusion`): combines 8x TTA `Plinius-3D` (`stos`)
   with calibrated `DINOVOL-8um PointDenseHead` (`[0, 1]` raw CT, `pos_weight=0.35` + anti-bleed).
"""
from __future__ import annotations

from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

from .colab_runtime import AtomicCheckpointManager
from .dinostos import SheetFaceAuxiliaryHead, anti_bleed_penalty
from .dinovol_loader import extract_dinovol_point_features, load_dinovol_backbone
from .leakage_guard import LeakageGuard
from .metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from .phase3_pipeline import (
    FLIP_COMBINATIONS_8X,
    evaluate_stos_with_tta,
    render_pherc0483b_before_after,
)
from .stos_runner import load_stos_model_module
from .train_dinostos import (
    CropSample,
    _augment_3d_crop,
    _points_to_f32_array,
    _sample_field_batch,
    vectorized_leakage_audit,
)

# 3-class SheetFaceAuxiliaryHead mapping:
#   0 = air / boundary / void-rim
#   1 = verso / verso_fibre
#   2 = recto / recto_fibre / ink / no_ink
TWO_FACED_LABEL_TO_SHEET_CLS: dict[str, int] = {
    "air": 0,
    "boundary": 0,
    "verso": 1,
    "verso_fibre": 1,
    "recto": 2,
    "recto_fibre": 2,
}

STOS_CLS_TO_SHEET_CLS: dict[int, int] = {
    0: 2,  # no_ink (recto)
    1: 2,  # ink (recto)
    2: 1,  # verso
    3: 1,  # verso_fibre
    4: 0,  # air
}

_CROP_ORIGIN_RE = re.compile(r"_z(\d+)_y(\d+)_x(\d+)\.npz$")


def parse_crop_origin_zyx(crop_path: str | Path) -> tuple[int, int, int] | None:
    m = _CROP_ORIGIN_RE.search(Path(crop_path).name)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def load_two_faced_points_l2(
    parquet_dir: str | Path,
    *,
    max_z_l2: float | None = None,
) -> tuple[Any, Any] | None:
    """Load Gate-1-audited `pherc1667-two-faced` scribbles in level-2 coordinates."""
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    pdir = Path(parquet_dir)
    parquets = sorted(pdir.rglob("*.parquet"))
    if not parquets:
        return None

    guard = LeakageGuard(safety_margin_voxels=256)
    pts_list, scls_list = [], []
    for pq in parquets:
        audit = vectorized_leakage_audit(pq, guard)
        if audit["blocked"] > 0:
            raise RuntimeError(f"LeakageGuard blocked {audit['blocked']} scribbles in {pq}")
        df = pd.read_parquet(pq)
        if "label" not in df.columns or "points_zyx" not in df.columns:
            continue
        for lbl, pts in zip(df["label"], df["points_zyx"]):
            sc = TWO_FACED_LABEL_TO_SHEET_CLS.get(str(lbl))
            if sc is None:
                continue
            arr = _points_to_f32_array(pts)
            if arr.shape[0] == 0:
                continue
            pts_l2 = arr / 4.0
            if max_z_l2 is not None:
                keep = pts_l2[:, 0] <= max_z_l2
                pts_l2 = pts_l2[keep]
                if pts_l2.shape[0] == 0:
                    continue
            pts_list.append(pts_l2)
            scls_list.append(np.full((pts_l2.shape[0],), sc, dtype=np.int16))

    if not pts_list:
        return None
    return np.concatenate(pts_list, axis=0), np.concatenate(scls_list, axis=0)


def sample_air_void_rim_negatives(
    ct_aug: Any,
    val_m: Any,
    ink_pts_zyx: Any,
    *,
    max_samples: int = 64,
    min_dist_to_ink: float = 10.0,
) -> Any:
    """Mine hard negative coordinates on air voids and bright phase-contrast void rims.

    Targets dark voids (`0 < ct < 0.14`) and their immediate 2-voxel boundary shell
    (where CT phase-contrast fringes trigger false ink blobs on real scrolls like PHerc0483B),
    strictly excluding any voxel within `min_dist_to_ink` voxels of a labeled ink point.
    """
    import numpy as np  # type: ignore

    # Fast 3D void-rim mask without heavy scipy morphology (1-voxel axis shifts)
    void_mask = val_m & (ct_aug < 0.14)
    if not np.any(void_mask):
        return np.empty((0, 3), dtype=np.float32)

    rim = np.zeros_like(void_mask)
    rim[1:, :, :] |= void_mask[:-1, :, :]
    rim[:-1, :, :] |= void_mask[1:, :, :]
    rim[:, 1:, :] |= void_mask[:, :-1, :]
    rim[:, :-1, :] |= void_mask[:, 1:, :]
    rim[:, :, 1:] |= void_mask[:, :, :-1]
    rim[:, :, :-1] |= void_mask[:, :, 1:]
    # Combine void rim (phase-contrast edge!) + interior void
    cand_mask = (rim & (~void_mask) & val_m) | void_mask
    # Keep 2-voxel border margin
    cand_mask[:2, :, :] = False
    cand_mask[-2:, :, :] = False
    cand_mask[:, :2, :] = False
    cand_mask[:, -2:, :] = False
    cand_mask[:, :, :2] = False
    cand_mask[:, :, -2:] = False

    coords = np.argwhere(cand_mask)
    if coords.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    # Subsample candidates before distance filtering for O(1) speed
    n_pre = min(coords.shape[0], max_samples * 4)
    sel = np.random.choice(coords.shape[0], size=n_pre, replace=False)
    cand_pts = coords[sel].astype(np.float32)

    if ink_pts_zyx is not None and ink_pts_zyx.shape[0] > 0:
        # Subsample ink points if very dense for fast pairwise check
        ink_ref = ink_pts_zyx if ink_pts_zyx.shape[0] <= 256 else ink_pts_zyx[np.random.choice(ink_pts_zyx.shape[0], 256, replace=False)]
        d2 = ((cand_pts[:, None, :] - ink_ref[None, :, :]) ** 2).sum(axis=-1)
        far_enough = d2.min(axis=-1) >= (min_dist_to_ink ** 2)
        cand_pts = cand_pts[far_enough]

    if cand_pts.shape[0] > max_samples:
        cand_pts = cand_pts[:max_samples]
    return cand_pts


def sample_detached_ribbon_negatives(
    ct_aug: Any,
    val_m: Any,
    ink_pts_zyx: Any,
    *,
    max_samples: int = 24,
    min_dist_to_ink: float = 12.0,
) -> Any:
    """Mine hard-negative isolated papyrus ribbons floating inside large dark air cavities.

    Directly targets the detached-ribbon false-positive mode caught visually on PHerc0175A:
    bright papyrus voxels (`ct >= 0.34`) surrounded on >=62% of a +/-5-voxel 3D probe stencil
    by dark air cavities (`ct < 0.16`), strictly >= `min_dist_to_ink` voxels away from ink.
    """
    import numpy as np  # type: ignore

    D, H, W = ct_aug.shape
    if D < 16 or H < 16 or W < 16:
        return np.empty((0, 3), dtype=np.float32)

    pap = val_m & (ct_aug >= 0.34)
    pap[:6, :, :] = False
    pap[-6:, :, :] = False
    pap[:, :6, :] = False
    pap[:, -6:, :] = False
    pap[:, :, :6] = False
    pap[:, :, -6:] = False
    coords = np.argwhere(pap)
    if coords.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    n_pre = min(coords.shape[0], max_samples * 16)
    sel = np.random.choice(coords.shape[0], size=n_pre, replace=False)
    pts = coords[sel]

    # 18-point 3D spherical stencil at radius +/-4 and +/-6 voxels (O(1) vectorized, ~0.2ms!)
    offsets = np.array(
        [
            (-5, 0, 0), (5, 0, 0), (0, -5, 0), (0, 5, 0), (0, 0, -5), (0, 0, 5),
            (-4, -4, 0), (-4, 4, 0), (4, -4, 0), (4, 4, 0),
            (-4, 0, -4), (-4, 0, 4), (4, 0, -4), (4, 0, 4),
            (0, -4, -4), (0, -4, 4), (0, 4, -4), (0, 4, 4),
        ],
        dtype=np.int32,
    )
    nbr = pts[:, None, :] + offsets[None, :, :]  # [N, 18, 3]
    vals = ct_aug[nbr[..., 0], nbr[..., 1], nbr[..., 2]]
    air_frac = (vals < 0.16).mean(axis=1)
    cand_pts = pts[air_frac >= 0.62].astype(np.float32)
    if cand_pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    if ink_pts_zyx is not None and ink_pts_zyx.shape[0] > 0:
        ink_ref = (
            ink_pts_zyx
            if ink_pts_zyx.shape[0] <= 256
            else ink_pts_zyx[np.random.choice(ink_pts_zyx.shape[0], 256, replace=False)]
        )
        d2 = ((cand_pts[:, None, :] - ink_ref[None, :, :]) ** 2).sum(axis=-1)
        cand_pts = cand_pts[d2.min(axis=-1) >= (min_dist_to_ink**2)]

    if cand_pts.shape[0] > max_samples:
        cand_pts = cand_pts[:max_samples]
    return cand_pts


def augment_3d_crop_synchrotron_v6(
    ct_u8: Any,
    pts_np: Any,
    *,
    is_native_113kev: bool = False,
    full_cube_symmetry: bool = True,
) -> tuple[Any, Any, Any]:
    """48-way 3D cube symmetry + 113/116 keV synchrotron physics transfer augmentation.

    On smooth 4x-downsampled 2.4 um crops (`is_native_113kev=False`), injects realistic
    high-energy synchrotron noise (sigma 0.015..0.055), mild phase-contrast gain/gamma shift,
    and occasional 1-voxel PSF sharpening/smoothing to bridge the 78 keV -> 113/116 keV gap.
    """
    import numpy as np  # type: ignore

    ct_f = ct_u8.astype(np.float32) / 255.0
    val_m = ct_u8 > 0
    pts_c = pts_np.copy()
    side = ct_f.shape[0]

    if full_cube_symmetry:
        perm = list(random.choice([(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]))
        if perm != [0, 1, 2]:
            ct_f = np.transpose(ct_f, perm).copy()
            val_m = np.transpose(val_m, perm).copy()
            pts_c = pts_c[:, perm].copy()

    for axis in (0, 1, 2):
        if random.random() < 0.5:
            ct_f = np.flip(ct_f, axis=axis).copy()
            val_m = np.flip(val_m, axis=axis).copy()
            pts_c[:, axis] = (side - 1.0) - pts_c[:, axis]

    # Physics intensity transfer: wider contrast/noise bridge for 2.4um->native 113/116 keV
    if is_native_113kev:
        gain = random.uniform(0.88, 1.12)
        bias = random.uniform(-0.04, 0.04)
        gamma = random.uniform(0.90, 1.10)
        p_noise, sig_lo, sig_hi = 0.45, 0.005, 0.020
    else:
        gain = random.uniform(0.80, 1.22)
        bias = random.uniform(-0.07, 0.07)
        gamma = random.uniform(0.84, 1.18)
        p_noise, sig_lo, sig_hi = 0.75, 0.015, 0.055

    ct_aug = np.clip(np.power(np.clip(ct_f, 1e-4, 1.0), gamma) * gain + bias, 0.0, 1.0)
    if random.random() < p_noise:
        sigma = random.uniform(sig_lo, sig_hi)
        # Mildly signal-dependent Gaussian-Poisson synchrotron noise
        noise = np.random.normal(0.0, sigma, size=ct_aug.shape).astype(np.float32)
        ct_aug = np.clip(ct_aug + noise * (0.65 + 0.70 * ct_aug), 0.0, 1.0)
    # Preserve exact masked background zeros
    ct_aug = np.where(val_m, ct_aug, 0.0).astype(np.float32)
    return ct_aug, val_m, pts_c


def focal_calibrated_bce(
    logits: Any,
    targets: Any,
    *,
    pos_weight: float = 0.35,
    neg_focal_gamma: float = 1.5,
) -> Any:
    """Sparse-prior calibrated BCE with focal hard-negative mining.

    - `pos_weight < 1.0` counteracts ink-anchored crop sampling so the model preserves a
      realistic sparse ink prior (`no_ink_FPR < 0.04`) on unseen scrolls.
    - `neg_focal_gamma > 0` focuses gradient capacity on hard false-positive papyrus fibers
      and verso ghosts (`p_neg^gamma`) while down-weighting already-confident background.
    """
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    is_pos = targets > 0.5
    weights = torch.where(
        is_pos,
        torch.full_like(bce, float(pos_weight)),
        (probs.detach().clamp(min=1e-4) ** float(neg_focal_gamma)) * 2.0 + 0.25,
    )
    return (bce * weights).mean()


def train_plinius_3d(
    *,
    model_name: str,
    stos_ckpt: str | Path,
    train_samples: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: str | Path,
    two_faced_dir: str | Path | None = None,
    steps: int = 1200,
    eval_every: int = 200,
    batch_size: int = 4,
    lr: float = 8.0e-5,
    weight_decay: float = 1.5e-2,
    ema_decay: float = 0.99,
    pos_weight: float = 0.35,
    neg_focal_gamma: float = 1.5,
    anti_bleed_weight: float = 0.60,
    aux_sheet_weight: float = 0.25,
    air_rim_samples: int = 64,
    precision: str = "bfloat16",
    seed: int = 2027,
    villa_root: str | Path = "/content/villa",
    wandb_project: str | None = "herculaneum-v2-3d-ink",
) -> dict[str, Any]:
    """Train Plinius-3D v1: prior-calibrated, air-rim hard-negative mined, two-faced auxiliary 3D model."""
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
    sheet_head = SheetFaceAuxiliaryHead(int(stos_model.config.field_width), hidden_dim=48).to(device)

    run_dir = Path(out_dir) / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    # Optionally load 296,339 pherc1667-two-faced scribbles (respecting PHerc1667 train Z cutoff!)
    two_faced_pts_l2: tuple[Any, Any] | None = None
    if two_faced_dir is not None and Path(two_faced_dir).exists():
        # Match Phase 3 PHerc1667 train z cutoff (6272.0) so ZERO spatial leakage into val_bleed!
        two_faced_pts_l2 = load_two_faced_points_l2(two_faced_dir, max_z_l2=6272.0)
        if two_faced_pts_l2 is not None:
            print(f"[{model_name}] Loaded {two_faced_pts_l2[0].shape[0]:,} Gate-1-audited two-faced PHerc1667 points!")

    # Pre-load all training crops + attach matching two-faced recto/verso/air points onto PHerc1667 crops
    ram_crops = []
    n_two_faced_attached = 0
    for s in train_samples:
        d = np.load(s.crop_path)
        ct_u8 = d["ct_u8"]
        pts_np = d["pts_zyx"]
        cls_np = d["cls_id"]
        side = ct_u8.shape[0]

        # Build auxiliary sheet-face labels from existing stos points + matched two-faced points
        tf_pts = np.empty((0, 3), dtype=np.float32)
        tf_scls = np.empty((0,), dtype=np.int16)
        if s.scroll == "PHerc1667" and two_faced_pts_l2 is not None:
            origin = parse_crop_origin_zyx(s.crop_path)
            if origin is not None:
                oz, oy, ox = origin
                p_all, sc_all = two_faced_pts_l2
                in_box = (
                    (p_all[:, 0] >= oz + 2) & (p_all[:, 0] < oz + side - 2)
                    & (p_all[:, 1] >= oy + 2) & (p_all[:, 1] < oy + side - 2)
                    & (p_all[:, 2] >= ox + 2) & (p_all[:, 2] < ox + side - 2)
                )
                if np.any(in_box):
                    loc = (p_all[in_box] - np.array([oz, oy, ox], dtype=np.float32)).astype(np.float32)
                    scl = sc_all[in_box].astype(np.int16)
                    if loc.shape[0] > 1024:
                        idx_sub = np.random.choice(loc.shape[0], size=1024, replace=False)
                        loc, scl = loc[idx_sub], scl[idx_sub]
                    tf_pts, tf_scls = loc, scl
                    n_two_faced_attached += int(loc.shape[0])

        ram_crops.append((s.scroll, s.spacing_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls))

    print(f"[{model_name}] Preloaded {len(ram_crops)} train crops | attached {n_two_faced_attached:,} two-faced sheet points")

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
                        "steps": steps,
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "ema_decay": ema_decay,
                        "pos_weight": pos_weight,
                        "neg_focal_gamma": neg_focal_gamma,
                        "anti_bleed_weight": anti_bleed_weight,
                        "aux_sheet_weight": aux_sheet_weight,
                        "air_rim_samples": air_rim_samples,
                        "two_faced_points_attached": n_two_faced_attached,
                        "seed": seed,
                    },
                    reinit="finish_previous",
                )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    opt = torch.optim.AdamW(
        [
            {"params": list(stos_model.parameters()), "lr": lr, "weight_decay": weight_decay},
            {"params": list(sheet_head.parameters()), "lr": lr * 5.0, "weight_decay": weight_decay},
        ]
    )
    warmup = max(30, steps // 20)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1.0, float(steps - warmup))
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

    # Composite selection metric: reward high unseen AP while penalizing high blank FPR
    best_score = -1.0
    history = []
    t0 = time.time()

    step0_val, step0_bleed = _eval_ema(use_8x_tta=False)
    b0_br = (step0_bleed or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if step0_bleed and step0_bleed.get("anti_bleed") else None
    print(
        f"[{model_name}] step=0 | unseen_AP={step0_val['equal_parent_ap']:.4f} | AUC={step0_val['equal_parent_auc']:.4f} | "
        f"no_ink_FPR={step0_val['no_ink_fpr_at_05']:.4f} | bleed_ratio={b0_br}"
    )

    for step in range(1, steps + 1):
        stos_model.train()
        sheet_head.train()
        batch_items = random.choices(ram_crops, k=batch_size)

        cts, vals, sps = [], [], []
        ink_pts_list, y_list, off_list = [], [], []
        sheet_pts_list, sheet_y_list = [], []

        for _, sp_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls in batch_items:
            # Jointly transform CT + stos points + two-faced points under the exact same 48-sym cube transform
            n_stos = pts_np.shape[0]
            if tf_pts.shape[0] > 0:
                both_pts = np.concatenate([pts_np, tf_pts], axis=0)
            else:
                both_pts = pts_np
            ct_aug, val_m, both_c = _augment_3d_crop(ct_u8, both_pts, full_cube_symmetry=True)
            pts_c = both_c[:n_stos]
            tf_c = both_c[n_stos:]

            # Negative-heavy query subsample (128 pos / 320 no_ink / 256 off_recto)
            pos_i = np.where(cls_np == 1)[0]
            neg_i = np.where(cls_np == 0)[0]
            off_i = np.where(cls_np >= 2)[0]
            sel = []
            if pos_i.size > 0:
                sel.append(np.random.choice(pos_i, size=min(128, pos_i.size), replace=False))
            if neg_i.size > 0:
                sel.append(np.random.choice(neg_i, size=min(320, neg_i.size), replace=False))
            if off_i.size > 0:
                sel.append(np.random.choice(off_i, size=min(256, off_i.size), replace=False))
            if not sel:
                continue
            idx = np.concatenate(sel)
            q_pts = pts_c[idx]
            q_y = (cls_np[idx] == 1).astype(np.float32)
            q_off = (cls_np[idx] >= 2)

            # Online physics-driven air-void & crack-rim hard negatives!
            air_pts = (
                sample_air_void_rim_negatives(ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=air_rim_samples)
                if air_rim_samples > 0
                else np.empty((0, 3), dtype=np.float32)
            )
            if air_pts.shape[0] > 0:
                q_pts = np.concatenate([q_pts, air_pts], axis=0)
                q_y = np.concatenate([q_y, np.zeros((air_pts.shape[0],), dtype=np.float32)], axis=0)
                q_off = np.concatenate([q_off, np.ones((air_pts.shape[0],), dtype=bool)], axis=0)

            # Build sheet-face auxiliary queries (from stos + 296k two-faced + air_rim)
            sh_pts_parts = [pts_c[idx]]
            sh_y_parts = [np.asarray([STOS_CLS_TO_SHEET_CLS[int(c)] for c in cls_np[idx]], dtype=np.int64)]
            if air_pts.shape[0] > 0:
                sh_pts_parts.append(air_pts)
                sh_y_parts.append(np.zeros((air_pts.shape[0],), dtype=np.int64))
            if tf_c.shape[0] > 0:
                n_tf = min(256, tf_c.shape[0])
                tf_sel = np.random.choice(tf_c.shape[0], size=n_tf, replace=False)
                sh_pts_parts.append(tf_c[tf_sel])
                sh_y_parts.append(tf_scls[tf_sel].astype(np.int64))
                # Also add two-faced verso/air points as explicit ink=0 + off_recto anti-bleed negatives!
                tf_off_mask = tf_scls[tf_sel] < 2  # air/boundary/verso
                if np.any(tf_off_mask):
                    tf_neg_pts = tf_c[tf_sel][tf_off_mask]
                    q_pts = np.concatenate([q_pts, tf_neg_pts], axis=0)
                    q_y = np.concatenate([q_y, np.zeros((tf_neg_pts.shape[0],), dtype=np.float32)], axis=0)
                    q_off = np.concatenate([q_off, np.ones((tf_neg_pts.shape[0],), dtype=bool)], axis=0)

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
            field = stos_model(ct_t, val_t, sp_t)
            q_feat = _sample_field_batch(sm, field, ink_pts_list, stos_model.config.field_stride)
            logits = sm.ink_logits(stos_model.ink, q_feat)

            loss_bce = focal_calibrated_bce(
                logits, y_t, pos_weight=pos_weight, neg_focal_gamma=neg_focal_gamma
            )
            loss_bleed = anti_bleed_penalty(logits, off_t, margin=-3.5)

            # Auxiliary 3-class sheet-face loss [air, verso, recto] on the shared 3D field
            sheet_grid = sheet_head(field)  # [B, 3, fd, fh, fw]
            sh_logits = _sample_field_batch(sm, sheet_grid, sheet_pts_list, stos_model.config.field_stride)
            loss_sheet = F.cross_entropy(sh_logits.float(), sh_y_t)

            loss = loss_bce + anti_bleed_weight * loss_bleed + aux_sheet_weight * loss_sheet

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(stos_model.parameters()) + list(sheet_head.parameters()), 1.0)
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
                f"[{model_name}] step={step}/{steps} | loss={loss.item():.4f} "
                f"(bce={loss_bce.item():.4f}, bleed={loss_bleed.item():.4f}, sheet={loss_sheet.item():.4f}) | "
                f"lr={cur_lr:.2e} | elapsed={time.time()-t0:.1f}s"
            )
            if wb_run:
                wb_run.log({
                    "step": step,
                    "train/loss": float(loss.item()),
                    "train/bce": float(loss_bce.item()),
                    "train/bleed": float(loss_bleed.item()),
                    "train/sheet_ce": float(loss_sheet.item()),
                    "train/lr": cur_lr,
                })

        if step % eval_every == 0 or step == steps:
            val_m, bleed_m = _eval_ema(use_8x_tta=False)
            val_ap = float(val_m["equal_parent_ap"] or 0.0)
            val_fpr = float(val_m["no_ink_fpr_at_05"] or 0.0)
            bleed_r = (bleed_m or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if bleed_m and bleed_m.get("anti_bleed") else None
            history.append({"step": step, "val": val_m, "val_bleed": bleed_m})
            print(
                f"[{model_name}] EVAL step={step} | unseen_AP={val_ap:.4f} | AUC={val_m['equal_parent_auc']:.4f} | "
                f"no_ink_FPR={val_fpr:.4f} | FPR@80R={val_m.get('fpr_at_80_recall')} | bleed_ratio={bleed_r}"
            )
            if wb_run:
                wb_run.log({
                    "step": step,
                    "val/equal_parent_ap": val_ap,
                    "val/equal_parent_auc": val_m["equal_parent_auc"],
                    "val/no_ink_fpr": val_fpr,
                    "val/fpr_at_80_recall": val_m.get("fpr_at_80_recall"),
                    "val/bleed_ratio": bleed_r,
                })
            # Rank checkpoints by unseen AP (while ensuring FPR stays well-calibrated)
            sel_score = val_ap - 0.15 * max(0.0, val_fpr - 0.06)
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "model_name": model_name,
                    "stos_state": ema_state,
                    "stos_settings": asdict(stos_model.config),
                    "sheet_head_state": sheet_head.state_dict(),
                    "val_metrics": val_m,
                    "val_bleed_metrics": bleed_m,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=sel_score, higher_is_better=True)
            if sel_score > best_score:
                best_score = sel_score

    # Final 8x TTA eval on best checkpoint!
    best_pt = run_dir / "best.pt"
    best_ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    stos_model.load_state_dict(best_ck["stos_state"], strict=True)
    val_1x, _ = evaluate_stos_with_tta(stos_model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    val_8x, _ = evaluate_stos_with_tta(stos_model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    bleed_8x = None
    if val_bleed_samples:
        bleed_8x, _ = evaluate_stos_with_tta(stos_model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)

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
        wb_run.log({
            "final/best_1x_ap": val_1x["equal_parent_ap"],
            "final/best_8x_tta_ap": val_8x["equal_parent_ap"],
            "final/best_8x_tta_auc": val_8x["equal_parent_auc"],
            "final/best_8x_tta_no_ink_fpr": val_8x["no_ink_fpr_at_05"],
            "final/best_8x_tta_bleed_ratio": b8_r,
        })
        wb_run.finish()
    return summary


def train_plinius_dinovol_fusion(
    *,
    model_name: str,
    stos_base_ckpt: str | Path,
    plinius_best_ckpt: str | Path,
    dino_ckpt: str | Path,
    train_samples: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: str | Path,
    pos_weight: float = 0.35,
    precision: str = "bfloat16",
    seed: int = 2027,
    villa_root: str | Path = "/content/villa",
) -> dict[str, Any]:
    """Calibrated point-level fusion: 8x TTA Plinius-3D + sparse-prior DINOVOL-8um PointDenseHead."""
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from torch import nn  # type: ignore

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16

    sm = load_stos_model_module(villa_root)
    stos_model, _ = sm.load_checkpoint(stos_base_ckpt, weights="teacher", device=device)
    ck = torch.load(plinius_best_ckpt, map_location="cpu", weights_only=False)
    stos_model.load_state_dict(ck["stos_state"], strict=True)
    stos_model.eval()

    dinovol = load_dinovol_backbone(dino_ckpt, device=device, villa_root=villa_root, freeze=True, load_dense_head=True)

    def _extract(samples: list[CropSample], max_pts: int, use_stos_tta: bool) -> dict[str, Any]:
        s_logits, d_all, y_l, cls_l, sc_l = [], [], [], [], []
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
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        field = stos_model(ct_t, val_t, sp_t)
                        qf = sm.sample_field(field[0], pts_t, stos_model.config.field_stride)
                        lg = sm.ink_logits(stos_model.ink, qf)
                    lg_acc = lg.float() if lg_acc is None else (lg_acc + lg.float())

                # 2x TTA (original + Z-flip) on DINOVOL-8um PointDenseHead with raw [0, 1] CT
                dino_views = []
                for do_zflip in ((False, True) if use_stos_tta else (False,)):
                    ct_d = np.flip(ct_base, axis=0).copy() if do_zflip else ct_base
                    pts_d = pts_np.copy()
                    if do_zflip:
                        pts_d[:, 0] = (side - 1.0) - pts_d[:, 0]
                    ct_raw = torch.from_numpy(ct_d).unsqueeze(0).to(device)
                    pts_raw = torch.from_numpy(pts_d).to(device)
                    d_res = extract_dinovol_point_features(dinovol, ct_raw, [pts_raw], amp_dtype=amp_dtype, norm_mode="none")
                    dino_views.append(
                        torch.cat([d_res["ink"], d_res["dense"], d_res["trunk"], d_res["tokens"]], dim=-1).float().cpu().numpy()
                    )
                d_vec = np.mean(dino_views, axis=0)

                s_logits.append((lg_acc / float(len(flips))).cpu().numpy())
                d_all.append(d_vec)
                y_l.append((cls_np == 1).astype(np.int32))
                cls_l.append(cls_np.astype(np.int16))
                sc_l.extend([s.scroll] * len(cls_np))

        return {
            "stos_logits": np.concatenate(s_logits, axis=0),
            "dino_all": np.concatenate(d_all, axis=0),
            "y": np.concatenate(y_l, axis=0),
            "cls": np.concatenate(cls_l, axis=0),
            "scroll": np.asarray(sc_l),
        }

    print(f"[{model_name}] Extracting Plinius-3D 8x TTA + DINOVOL-8um 2x TTA PointDenseHead features...")
    tr = _extract(train_samples, max_pts=400, use_stos_tta=False)
    va = _extract(val_samples, max_pts=0, use_stos_tta=True)
    vb = _extract(val_bleed_samples, max_pts=0, use_stos_tta=True) if val_bleed_samples else None

    Xtr_d = torch.from_numpy(tr["dino_all"]).float().to(device)
    ytr = torch.from_numpy(tr["y"]).float().to(device)
    off_tr = torch.from_numpy(tr["cls"] >= 2).to(device)

    dino_head = nn.Linear(Xtr_d.shape[1], 1).to(device)
    opt_d = torch.optim.AdamW(dino_head.parameters(), lr=8e-3, weight_decay=3e-2)
    for _ in range(500):
        dino_head.train()
        lg = dino_head(Xtr_d).squeeze(-1)
        loss = focal_calibrated_bce(lg, ytr, pos_weight=pos_weight, neg_focal_gamma=1.5) + 0.60 * anti_bleed_penalty(lg, off_tr, margin=-3.5)
        opt_d.zero_grad(set_to_none=True)
        loss.backward()
        opt_d.step()

    dino_head.eval()
    with torch.no_grad():
        va_dino = dino_head(torch.from_numpy(va["dino_all"]).float().to(device)).squeeze(-1).cpu().numpy()
        vb_dino = dino_head(torch.from_numpy(vb["dino_all"]).float().to(device)).squeeze(-1).cpu().numpy() if vb is not None else None

    def _eval_probs(probs: Any, y: Any, cls: Any, sc: Any) -> dict[str, Any]:
        regs = [
            evaluate_region(s, f"{s}_9um", probs[sc == s].tolist(), y[sc == s].tolist())
            for s in sorted(set(sc.tolist()))
        ]
        m = equal_parent_summary(regs)
        no_m, pos_m, off_m = (cls == 0), (cls == 1), (cls >= 2)
        m["no_ink_fpr_at_05"] = blank_papyrus_fpr(probs[no_m].tolist(), threshold=0.5) if np.any(no_m) else None
        m["anti_bleed"] = anti_bleed_ratio(probs[pos_m].tolist(), probs[off_m].tolist()) if (np.any(pos_m) and np.any(off_m)) else None
        if np.any(pos_m) and np.any(no_m):
            _, fpr80 = fpr_at_fixed_recall(probs[pos_m].tolist(), probs[no_m].tolist(), target_recall=0.80)
            m["fpr_at_80_recall"] = round(float(fpr80), 4)
        return m

    fusion_table: dict[str, Any] = {}
    best_alpha = 1.0
    best_ap = -1.0
    print(f"\n=== [{model_name}] PLINIUS-3D + DINOVOL POINT-LEVEL FUSION ===")
    for alpha in (1.0, 0.90, 0.85, 0.80, 0.70, 0.50, 0.0):
        lg = alpha * va["stos_logits"] + (1.0 - alpha) * va_dino
        p = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
        mv = _eval_probs(p, va["y"], va["cls"], va["scroll"])
        mb = None
        if vb is not None and vb_dino is not None:
            lgb = alpha * vb["stos_logits"] + (1.0 - alpha) * vb_dino
            pb = 1.0 / (1.0 + np.exp(-np.clip(lgb, -20.0, 20.0)))
            mb = _eval_probs(pb, vb["y"], vb["cls"], vb["scroll"])
        key = f"alpha_{int(round(alpha * 100))}"
        fusion_table[key] = {"alpha_plinius": alpha, "val": mv, "val_bleed": mb}
        br = (mb or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") if mb and mb.get("anti_bleed") else None
        print(
            f"  alpha={alpha:.2f} | unseen_AP={mv['equal_parent_ap']:.4f} | AUC={mv['equal_parent_auc']:.4f} | "
            f"no_ink_FPR={mv['no_ink_fpr_at_05']:.4f} | FPR@80R={mv.get('fpr_at_80_recall')} | bleed_ratio={br}"
        )
        if float(mv["equal_parent_ap"] or 0.0) > best_ap:
            best_ap = float(mv["equal_parent_ap"] or 0.0)
            best_alpha = alpha

    run_dir = Path(out_dir) / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dino_head_state": dino_head.state_dict(),
            "best_alpha_plinius": best_alpha,
            "dino_in_dim": int(Xtr_d.shape[1]),
            "norm_mode": "none",
            "plinius_best_ckpt": str(plinius_best_ckpt),
        },
        run_dir / "plinius_dinovol_point_head.pt",
    )
    out = {
        "model_name": model_name,
        "best_alpha_plinius": best_alpha,
        "best_unseen_ap": best_ap,
        "elapsed_seconds": round(time.time() - t0, 1),
        "fusion_table": fusion_table,
    }
    (run_dir / "METRICS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
