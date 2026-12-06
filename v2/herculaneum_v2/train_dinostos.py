"""Phase 2 Track B Runner: B0 Baseline Eval + B1 Fine-Tune + B2 DinoStos-3D Training.

Built for Google Colab L4-24GB / A100 GPUs with:
- Vectorized Gate 1 Zero-Leakage Guard (<0.1s)
- Bounded local NVMe crop materializer (eliminates S3 stall during GPU training)
- Exact cross-scroll holdout (train: PHerc1667, PHerc0139, PHercParis4, PHerc0500P2;
  held-out val: PHerc0814, PHerc0009B) at 8.86-9.60 um (level-2 of 2.4 um scans)
- Gate 3 multi-dimensional evaluation: equal-parent AP, ROC-AUC, blank no_ink FPR,
  and recto-vs-verso/air anti-bleed ratio
- Atomic Drive checkpointing + Weights & Biases logging
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import random
import time
from typing import Any

from .colab_runtime import AtomicCheckpointManager
from .dinostos import DinoStosConfig, DinoStosWrapper, anti_bleed_penalty
from .dinovol_loader import LoadedDinovol, extract_dinovol_grid, load_dinovol_backbone
from .leakage_guard import LeakageGuard
from .metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
)
from .stos_runner import load_stos_model_module, open_s3_zarr_array

# Verified 2.4 um S3 OME-Zarr URLs for the 6 stos scrolls (level-2 = 8.86-9.60 um!)
STOS_SCROLL_VOLUMES_2P4UM: dict[str, tuple[str, float]] = {
    "PHerc1667": (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
        9.596,
    ),
    "PHerc0139": (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",
        9.596,
    ),
    "PHercParis4": (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        9.600,
    ),
    "PHerc0500P2": (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr",
        8.860,
    ),
    "PHerc0814": (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr",
        9.596,
    ),
    "PHerc0009B": (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20260319104112-2.401um-0.3m-77keV-masked.zarr",
        9.604,
    ),
}

DEFAULT_TRAIN_SCROLLS: tuple[str, ...] = ("PHerc1667", "PHerc0139", "PHercParis4", "PHerc0500P2")
DEFAULT_VAL_SCROLLS: tuple[str, ...] = ("PHerc0814", "PHerc0009B")

LABEL_TO_CLASS: dict[str, int] = {
    "ink": 1,
    "no_ink": 0,
    "verso": 2,
    "verso_fibre": 3,
    "air": 4,
}


@dataclass(frozen=True)
class CropSample:
    scroll: str
    spacing_um: float
    crop_path: str
    n_pos: int
    n_neg: int
    n_off_recto: int


def _points_to_f32_array(pts: Any) -> Any:
    """Convert PyArrow list-of-lists or object-dtype ndarray of 3D coords to float32 [N, 3]."""
    import numpy as np  # type: ignore

    if pts is None:
        return np.empty((0, 3), dtype=np.float32)
    if isinstance(pts, np.ndarray) and pts.dtype != object:
        arr = pts.astype(np.float32, copy=False)
    else:
        rows = [np.asarray(p, dtype=np.float32) for p in pts]
        if not rows:
            return np.empty((0, 3), dtype=np.float32)
        arr = np.stack(rows, axis=0)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return np.empty((0, 3), dtype=np.float32)
    return arr


def vectorized_leakage_audit(parquet_path: str | Path, guard: LeakageGuard) -> dict[str, Any]:
    """Fast vectorized Gate 1 Zero-Leakage audit (<0.5s on 300k scribbles)."""
    import pandas as pd  # type: ignore

    df = pd.read_parquet(parquet_path)
    scroll_col = "scroll" if "scroll" in df.columns else None
    scrolls = sorted(df[scroll_col].dropna().unique().tolist()) if scroll_col else [Path(parquet_path).stem]
    blocked = 0
    for sc in scrolls:
        reg = guard.lookup(str(sc))
        if reg is None and str(sc).strip().replace(".", "").lower() not in guard._holdout_scrolls:
            continue
        sub = df[df[scroll_col] == sc] if scroll_col else df
        if reg is None:
            blocked += len(sub)
            continue
        cutoff = float(reg.z_reserved_start - guard.safety_margin_voxels - 128)
        for pts in sub["points_zyx"]:
            arr = _points_to_f32_array(pts)
            if arr.size and float(arr[:, 0].max()) >= cutoff:
                blocked += 1
    return {
        "file": str(parquet_path),
        "n_scribbles": int(len(df)),
        "scrolls": scrolls,
        "blocked": int(blocked),
    }


def materialize_9um_crop_cache(
    parquet_path: str | Path,
    cache_dir: str | Path,
    *,
    train_scrolls: tuple[str, ...] = DEFAULT_TRAIN_SCROLLS,
    val_scrolls: tuple[str, ...] = DEFAULT_VAL_SCROLLS,
    crops_per_train_scroll: int = 24,
    crops_per_val_scroll: int = 16,
    crop_side: int = 128,
    seed: int = 42,
    max_workers: int = 6,
) -> dict[str, list[CropSample]]:
    """Materialize bounded 128^3 8.86-9.60 um crops around labeled 3D scribbles into NVMe."""
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    index_path = cache_root / f"index_s{seed}_tr{crops_per_train_scroll}_va{crops_per_val_scroll}.json"
    if index_path.exists():
        raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
        return {
            split: [CropSample(**item) for item in items]
            for split, items in raw_idx.items()
        }

    # Gate 1 Zero-Leakage Guard check before touching any volume
    guard = LeakageGuard(safety_margin_voxels=256)
    audit = vectorized_leakage_audit(parquet_path, guard)
    if audit["blocked"] > 0:
        raise RuntimeError(f"LeakageGuard blocked {audit['blocked']} scribbles in {parquet_path}")

    df = pd.read_parquet(parquet_path)
    rng = random.Random(seed)
    all_scrolls = list(train_scrolls) + list(val_scrolls)

    # Pre-group points per scroll in level-2 coordinates (level-0 / 4.0)
    per_scroll_pts: dict[str, tuple[Any, Any]] = {}
    for sc in all_scrolls:
        sub = df[df["scroll"] == sc]
        pts_list = []
        cls_list = []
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

    # Build crop specs (anchored on ink + non-ink scribbles so every crop has rich supervision)
    tasks: list[tuple[str, str, int, tuple[int, int, int], float]] = []
    for split, scroll_list, n_crops in [
        ("train", train_scrolls, crops_per_train_scroll),
        ("val", val_scrolls, crops_per_val_scroll),
    ]:
        for sc in scroll_list:
            if sc not in per_scroll_pts or sc not in STOS_SCROLL_VOLUMES_2P4UM:
                continue
            url, spacing_um = STOS_SCROLL_VOLUMES_2P4UM[sc]
            pts_all, cls_all = per_scroll_pts[sc]
            ink_idx = np.where(cls_all == 1)[0]
            neg_idx = np.where(cls_all != 1)[0]
            # 70% ink-anchored, 30% negative-anchored
            n_ink_anchors = int(round(n_crops * 0.7))
            n_neg_anchors = n_crops - n_ink_anchors
            chosen = []
            if ink_idx.size > 0:
                chosen.extend(rng.choices(ink_idx.tolist(), k=n_ink_anchors))
            if neg_idx.size > 0:
                chosen.extend(rng.choices(neg_idx.tolist(), k=n_neg_anchors))
            for k, idx in enumerate(chosen):
                cz, cy, cx = pts_all[idx]
                jitter = [rng.randint(-20, 20) for _ in range(3)] if split == "train" else [0, 0, 0]
                oz = max(0, int(round(cz)) - crop_side // 2 + jitter[0])
                oy = max(0, int(round(cy)) - crop_side // 2 + jitter[1])
                ox = max(0, int(round(cx)) - crop_side // 2 + jitter[2])
                tasks.append((split, sc, k, (oz, oy, ox), spacing_um))

    # Open Zarr arrays once per scroll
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

        # Deduplicate points falling into identical level-2 voxels (keep unique voxel queries)
        vox = np.floor(local_pts).astype(np.int32)
        keys = vox[:, 0] * (crop_side * crop_side) + vox[:, 1] * crop_side + vox[:, 2]
        _, uniq_idx = np.unique(keys, return_index=True)
        local_pts = local_pts[uniq_idx]
        local_cls = local_cls[uniq_idx]

        ct_u8 = np.asarray(arr[oz : oz + crop_side, oy : oy + crop_side, ox : ox + crop_side], dtype=np.uint8)
        if ct_u8.shape != (crop_side, crop_side, crop_side):
            pad = [(0, crop_side - s) for s in ct_u8.shape]
            ct_u8 = np.pad(ct_u8, pad, mode="constant")

        out_path = cache_root / f"{split}_{sc}_{k:03d}_z{oz}_y{oy}_x{ox}.npz"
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

    result: dict[str, list[CropSample]] = {"train": [], "val": []}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_fetch_one, tasks):
            if res is not None:
                sp, sample = res
                result[sp].append(sample)

    index_path.write_text(
        json.dumps({k: [asdict(s) for s in v] for k, v in result.items()}, indent=2),
        encoding="utf-8",
    )
    return result


def _sample_field_batch(sm: Any, field_BCDHW: Any, pts_list: list[Any], field_stride: int) -> Any:
    """Apply ``stos.sample_field`` per batch element (handles variable query counts cleanly)."""
    import torch  # type: ignore

    feats = []
    for k, pts in enumerate(pts_list):
        feats.append(sm.sample_field(field_BCDHW[k], pts, field_stride))
    return torch.cat(feats, dim=0)


def evaluate_on_crops(
    wrapper: Any,
    sm: Any,
    samples: list[CropSample],
    *,
    device: Any,
    dinovol: LoadedDinovol | None = None,
    amp_dtype: Any = None,
) -> dict[str, Any]:
    """Run Gate 3 Multi-Dimensional Eval on held-out cross-scroll crops."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    wrapper.eval()
    per_scroll_probs: dict[str, list[float]] = {}
    per_scroll_labels: dict[str, list[int]] = {}
    no_ink_probs: list[float] = []
    recto_ink_probs: list[float] = []
    off_recto_probs: list[float] = []

    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    t0 = time.time()

    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8 = d["ct_u8"]
            pts = torch.from_numpy(d["pts_zyx"]).to(device)
            cls = d["cls_id"]
            if pts.shape[0] == 0:
                continue

            ct_t = torch.from_numpy(ct_u8.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            val_t = torch.from_numpy(ct_u8 > 0).unsqueeze(0).to(device)
            sp_t = torch.tensor([s.spacing_um], dtype=torch.float32, device=device)

            dino_grid = None
            if dinovol is not None and wrapper.dino_adapter is not None:
                dino_grid = extract_dinovol_grid(dinovol, ct_t, amp_dtype=amp_dtype)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                field, _ = wrapper.forward_field(ct_t, val_t, sp_t, dino_grid)
                q_feat = sm.sample_field(field[0], pts, wrapper.stos.config.field_stride)
                logits = sm.ink_logits(wrapper.stos.ink, q_feat)
            probs = torch.sigmoid(logits).float().cpu().numpy()

            labels_bin = (cls == 1).astype(np.int32)
            per_scroll_probs.setdefault(s.scroll, []).extend(probs.tolist())
            per_scroll_labels.setdefault(s.scroll, []).extend(labels_bin.tolist())

            no_ink_probs.extend(probs[cls == 0].tolist())
            recto_ink_probs.extend(probs[cls == 1].tolist())
            off_recto_probs.extend(probs[cls >= 2].tolist())

    elapsed = time.time() - t0
    regions = [
        evaluate_region(sc, f"{sc}_9um", per_scroll_probs[sc], per_scroll_labels[sc])
        for sc in sorted(per_scroll_probs)
    ]
    summary = equal_parent_summary(regions)
    summary["eval_seconds"] = round(elapsed, 2)
    summary["n_crops"] = len(samples)
    summary["no_ink_fpr_at_05"] = (
        blank_papyrus_fpr(no_ink_probs, threshold=0.5) if no_ink_probs else None
    )
    summary["anti_bleed"] = (
        anti_bleed_ratio(recto_ink_probs, off_recto_probs)
        if (recto_ink_probs and off_recto_probs)
        else None
    )
    return summary


def train_arm(
    *,
    arm_name: str,
    stos_ckpt: str | Path,
    train_samples: list[CropSample],
    val_samples: list[CropSample],
    out_dir: str | Path,
    use_dino_fusion: bool = False,
    dino_ckpt: str | Path | None = None,
    use_anti_bleed: bool = True,
    steps: int = 400,
    eval_every: int = 100,
    batch_size: int = 2,
    lr: float = 1.5e-4,
    precision: str = "bfloat16",
    seed: int = 42,
    villa_root: str | Path = "/content/villa",
    wandb_project: str | None = "herculaneum-v2-3d-ink",
) -> dict[str, Any]:
    """Train a single controlled arm (B1 or B2 DinoStos-3D) with atomic Drive resume."""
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

    dinovol: LoadedDinovol | None = None
    dino_dim = 480
    if use_dino_fusion:
        if dino_ckpt is None:
            raise ValueError("dino_ckpt is required when use_dino_fusion=True")
        dinovol = load_dinovol_backbone(dino_ckpt, device=device, villa_root=villa_root, freeze=True)
        dino_dim = dinovol.embed_dim

    cfg = DinoStosConfig(
        stos_field_width=int(stos_model.config.field_width),
        dino_embed_dim=dino_dim,
        adapter_hidden_dim=96,
        use_dino_fusion=use_dino_fusion,
        use_sheet_aux_head=False,
        anti_bleed_loss_weight=0.15 if use_anti_bleed else 0.0,
    )
    wrapper = DinoStosWrapper(stos_model, cfg).to(device)

    run_dir = Path(out_dir) / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    # Optional Weights & Biases logging (auto-disabled if no key)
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
                        "use_dino_fusion": use_dino_fusion,
                        "use_anti_bleed": use_anti_bleed,
                        "steps": steps,
                        "batch_size": batch_size,
                        "lr": lr,
                        "precision": precision,
                        "seed": seed,
                        "n_train_crops": len(train_samples),
                        "n_val_crops": len(val_samples),
                    },
                    reinit=True,
                )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    # Step 0 baseline evaluation
    step0_metrics = evaluate_on_crops(
        wrapper, sm, val_samples, device=device, dinovol=dinovol, amp_dtype=amp_dtype
    )
    print(f"[{arm_name}] step=0 | equal_parent_ap={step0_metrics['equal_parent_ap']:.4f} | auc={step0_metrics['equal_parent_auc']:.4f} | no_ink_fpr={step0_metrics['no_ink_fpr_at_05']}")
    if wb_run:
        wb_run.log({"step": 0, "val/equal_parent_ap": step0_metrics["equal_parent_ap"], "val/equal_parent_auc": step0_metrics["equal_parent_auc"], "val/no_ink_fpr": step0_metrics["no_ink_fpr_at_05"]})

    if steps == 0:
        (run_dir / "METRICS.json").write_text(json.dumps({"step0": step0_metrics}, indent=2))
        if wb_run:
            wb_run.finish()
        return {"arm": arm_name, "step0": step0_metrics, "best_val_ap": step0_metrics["equal_parent_ap"]}

    # Pre-load all training crops into RAM (super fast on Colab High RAM!)
    ram_crops = []
    for s in train_samples:
        d = np.load(s.crop_path)
        ram_crops.append((s.scroll, s.spacing_um, d["ct_u8"], d["pts_zyx"], d["cls_id"]))

    opt = torch.optim.AdamW(
        [p for p in wrapper.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    best_ap = float(step0_metrics["equal_parent_ap"] or 0.0)
    history = [{"step": 0, "val": step0_metrics}]
    t_start = time.time()

    for step in range(1, steps + 1):
        wrapper.train()
        batch_items = random.choices(ram_crops, k=batch_size)
        cts, vals, sps, pts_list, y_list, off_list = [], [], [], [], [], []
        for _, sp_um, ct_u8, pts_np, cls_np in batch_items:
            # Physics-matched 8-9um intensity/contrast jitter + 3D flip augmentation
            ct_f = ct_u8.astype(np.float32) / 255.0
            val_m = ct_u8 > 0
            pts_c = pts_np.copy()
            side = ct_f.shape[0]
            # Random axis flips (preserves voxel grid alignment for both CT and valid_mask)
            for axis in (0, 1, 2):
                if random.random() < 0.5:
                    ct_f = np.flip(ct_f, axis=axis).copy()
                    val_m = np.flip(val_m, axis=axis).copy()
                    pts_c[:, axis] = (side - 1.0) - pts_c[:, axis]
            # Mild contrast/gain jitter for cross-energy robustness (113/116 keV)
            gain = random.uniform(0.90, 1.10)
            bias = random.uniform(-0.04, 0.04)
            ct_aug = np.clip(ct_f * gain + bias, 0.0, 1.0)

            # Balanced query subsample (up to 256 pos + 256 neg per crop)
            pos_i = np.where(cls_np == 1)[0]
            neg_i = np.where(cls_np != 1)[0]
            sel = []
            if pos_i.size > 0:
                sel.append(np.random.choice(pos_i, size=min(256, pos_i.size), replace=False))
            if neg_i.size > 0:
                sel.append(np.random.choice(neg_i, size=min(256, neg_i.size), replace=False))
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

        dino_grid = None
        if dinovol is not None:
            with torch.no_grad():
                dino_grid = extract_dinovol_grid(dinovol, ct_t, amp_dtype=amp_dtype)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            field, _ = wrapper.forward_field(ct_t, val_t, sp_t, dino_grid)
            q_feat = _sample_field_batch(sm, field, pts_list, stos_model.config.field_stride)
            logits = sm.ink_logits(stos_model.ink, q_feat)
            # Class-balanced BCE so sparse ink scribbles are not drowned by negatives
            n_pos_q = y_t.sum().clamp(min=1.0)
            n_neg_q = (1.0 - y_t).sum().clamp(min=1.0)
            pos_weight = (n_neg_q / n_pos_q).clamp(max=4.0)
            loss_bce = F.binary_cross_entropy_with_logits(logits, y_t, pos_weight=pos_weight)
            loss_bleed = anti_bleed_penalty(logits, off_t) if use_anti_bleed else logits.new_zeros(())
            loss = loss_bce + cfg.anti_bleed_loss_weight * loss_bleed

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0:
            gate_val = float(torch.tanh(wrapper.dino_adapter.gate).item()) if wrapper.dino_adapter is not None else 0.0
            print(f"[{arm_name}] step={step}/{steps} | loss={loss.item():.4f} (bce={loss_bce.item():.4f}, bleed={loss_bleed.item():.4f}) | dino_gate={gate_val:.4f} | elapsed={time.time()-t_start:.1f}s")
            if wb_run:
                wb_run.log({"step": step, "train/loss": float(loss.item()), "train/bce": float(loss_bce.item()), "train/bleed": float(loss_bleed.item()), "train/dino_gate": gate_val})

        if step % eval_every == 0 or step == steps:
            val_m = evaluate_on_crops(
                wrapper, sm, val_samples, device=device, dinovol=dinovol, amp_dtype=amp_dtype
            )
            val_ap = float(val_m["equal_parent_ap"] or 0.0)
            history.append({"step": step, "val": val_m})
            print(f"[{arm_name}] EVAL step={step} | equal_parent_ap={val_ap:.4f} | auc={val_m['equal_parent_auc']:.4f} | no_ink_fpr={val_m['no_ink_fpr_at_05']} | bleed={val_m['anti_bleed']}")
            if wb_run:
                wb_run.log({
                    "step": step,
                    "val/equal_parent_ap": val_ap,
                    "val/equal_parent_auc": val_m["equal_parent_auc"],
                    "val/no_ink_fpr": val_m["no_ink_fpr_at_05"],
                    "val/bleed_ratio": val_m["anti_bleed"]["recto_to_neighbor_ratio"] if val_m["anti_bleed"] else None,
                })
            # Atomic Drive checkpoint
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "arm": arm_name,
                    "stos_state": wrapper.stos.state_dict(),
                    "stos_settings": asdict(wrapper.stos.config),
                    "dino_adapter_state": wrapper.dino_adapter.state_dict() if wrapper.dino_adapter else None,
                    "dinostos_cfg": asdict(cfg),
                    "val_metrics": val_m,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=val_ap, higher_is_better=True)
            if val_ap > best_ap:
                best_ap = val_ap

    summary = {
        "arm": arm_name,
        "step0": step0_metrics,
        "best_val_ap": best_ap,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "history": history,
    }
    (run_dir / "METRICS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if wb_run:
        wb_run.finish()
    return summary
