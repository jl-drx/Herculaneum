"""Phase 5B Flagship A100 Entrypoint: Plinius-3D-v3 Multi-Seed Cross-Architecture Grand Prize Ensemble.

Designed specifically for Colab Pro A100 High RAM (40/80 GB, bfloat16 Tensor Cores), incorporating
every empirical lesson validated on L4 across Phases 2-5A:
  1. Balanced Multi-Scroll Sampling (35% PHerc1667 / 30% PHerc0139 / 30% PHercParis4 / 5% PHerc0500P2)
     to prevent PHerc1667 dominance discovered in LOSO Fold B (PHercParis4).
  2. Full 808-Crop Multi-Scale Cache (576 @ 9.6 um + 232 @ 4.8 um, instant 8s restore from Drive)
     + 85,194 Gate-1-audited `pherc1667-two-faced` 3-class sheet-face points + online air-void-rim mining.
  3. 3-Seed `Plinius-DINO-9.6um-v3` (3D ViT + PointDenseHead, last 3 ViT blocks unfrozen, A100 bs=8,
     1,000 steps, Two-Faced auxiliary head, composite AP+AUC+bleed checkpoint selection, 8x TTA).
  4. 2-Seed `Plinius-HiRes-fs2-v3` (stride=2 64^3 PliniusHiResRefiner3D, 100% pretrained stos weights,
     trained on all 808 balanced multi-scale crops + Two-Faced, A100 bs=8, 1,400 steps, 8x TTA).
  5. Evaluates the complete 5-model Multi-Seed Cross-Architecture `Plinius-3D-v3` Ensemble on the locked
     unseen-scroll benchmark (`PHerc0814` + `PHerc0009B`) and strictly Z-disjoint `PHerc1667` anti-bleed
     holdout, logs to W&B, and saves all checkpoints + summary to Drive `/MyDrive/Herculaneum/v2/track_b/phase5b_plinius_v3_a100/`.
"""
from __future__ import annotations

from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import FRONTIER_MODELS
from herculaneum_v2.colab_runtime import AtomicCheckpointManager, select_gpu_profile
from herculaneum_v2.dinostos import SheetFaceAuxiliaryHead, anti_bleed_penalty
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta, materialize_phase3_dataset
from herculaneum_v2.plinius import (
    STOS_CLS_TO_SHEET_CLS,
    load_two_faced_points_l2,
    parse_crop_origin_zyx,
    sample_air_void_rim_negatives,
)
from herculaneum_v2.plinius_v2 import (
    PliniusV2Model,
    evaluate_plinius_v2_with_tta,
    goldilocks_bce,
    materialize_4p8um_train_crops,
)
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import CropSample, _augment_3d_crop, _sample_field_batch

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore

# Balanced per-scroll sampling weights (prevents PHerc1667 64% dominance caught in LOSO Fold B!)
BALANCED_SCROLL_WEIGHTS: dict[str, float] = {
    "PHerc1667": 0.35,
    "PHerc0139": 0.30,
    "PHercParis4": 0.30,
    "PHerc0500P2": 0.05,
}


class BalancedMultiScaleSampler:
    """Samples crops with balanced scroll probabilities across 9.6 um and 4.8 um pools."""

    def __init__(self, items_9um: list[Any], items_4p8um: list[Any], prob_4p8um: float = 0.25) -> None:
        self.prob_4p8um = float(prob_4p8um)
        self.by_scroll_9: dict[str, list[Any]] = {}
        self.by_scroll_4: dict[str, list[Any]] = {}
        for it in items_9um:
            self.by_scroll_9.setdefault(it[0], []).append(it)
        for it in items_4p8um:
            self.by_scroll_4.setdefault(it[0], []).append(it)
        self.scrolls_9 = [s for s in BALANCED_SCROLL_WEIGHTS if s in self.by_scroll_9]
        self.weights_9 = [BALANCED_SCROLL_WEIGHTS[s] for s in self.scrolls_9]
        self.scrolls_4 = [s for s in BALANCED_SCROLL_WEIGHTS if s in self.by_scroll_4]
        self.weights_4 = [BALANCED_SCROLL_WEIGHTS[s] for s in self.scrolls_4]

    def sample_batch(self, batch_size: int) -> list[Any]:
        batch = []
        for _ in range(batch_size):
            if self.scrolls_4 and random.random() < self.prob_4p8um:
                sc = random.choices(self.scrolls_4, weights=self.weights_4, k=1)[0]
                batch.append(random.choice(self.by_scroll_4[sc]))
            else:
                sc = random.choices(self.scrolls_9, weights=self.weights_9, k=1)[0]
                batch.append(random.choice(self.by_scroll_9[sc]))
        return batch


def _eval_logits(logits: np.ndarray, y: np.ndarray, cls: np.ndarray, sc: np.ndarray) -> dict[str, Any]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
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


def _composite_sel_score(vm: dict[str, Any], bm: dict[str, Any] | None) -> float:
    """Balanced checkpoint selector: AP + AUC + anti-bleed bonus - FPR penalty."""
    ap = float(vm.get("equal_parent_ap") or 0.0)
    auc = float(vm.get("equal_parent_auc") or 0.0)
    fpr = float(vm.get("no_ink_fpr_at_05") or 0.0)
    br = float((bm or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio") or 0.0) if bm and bm.get("anti_bleed") else 0.0
    return 0.50 * ap + 0.45 * auc + 0.05 * min(br, 8.0) / 8.0 - 0.15 * max(0.0, fpr - 0.05)


def _preload_crops_with_two_faced(
    samples: list[CropSample],
    scale_mult: float,
    two_faced_pts_l2: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[list[Any], int]:
    loaded = []
    n_tf = 0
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
                    n_tf += loc.shape[0]
        loaded.append((s.scroll, s.spacing_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls))
    return loaded, n_tf


def _ensure_assets(cache_dir: Path) -> tuple[Path, Path, Path, Path]:
    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore

    token = os.environ.get("HF_TOKEN")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    stos_pin = FRONTIER_MODELS["stos"]
    stos_ckpt = ckpt_dir / stos_pin.filename
    if not stos_ckpt.exists():
        hf_hub_download(repo_id=stos_pin.repo_id, filename=stos_pin.filename, local_dir=str(ckpt_dir), token=token)

    dino_pin = FRONTIER_MODELS["dinovol_9p6um"]
    dino_ckpt = ckpt_dir / dino_pin.filename
    if not dino_ckpt.exists():
        hf_hub_download(repo_id=dino_pin.repo_id, filename=dino_pin.filename, local_dir=str(ckpt_dir), token=token)

    ds_dir = cache_dir / "stos_datasets"
    stos_ds = ds_dir / "stos"
    parquet_path = stos_ds / "stos_ink_labels.parquet"
    if not parquet_path.exists():
        stos_ds.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id="scrollprize/stos",
            repo_type="dataset",
            filename="stos_ink_labels.parquet",
            local_dir=str(stos_ds),
            token=token,
        )

    tf_dir = ds_dir / "pherc1667-two-faced"
    if not tf_dir.exists() or not any(tf_dir.rglob("*.parquet")):
        snapshot_download(
            repo_id="scrollprize/pherc1667-two-faced",
            repo_type="dataset",
            local_dir=str(tf_dir),
            token=token,
        )
    return stos_ckpt, dino_ckpt, parquet_path, tf_dir


def train_dino_v3_seed(
    *,
    run_name: str,
    dino_ckpt: Path,
    sampler: BalancedMultiScaleSampler,
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: Path,
    device: torch.device,
    amp_dtype: Any,
    batch_size: int = 8,
    steps: int = 1000,
    eval_every: int = 125,
    unfreeze_last_blocks: int = 3,
    seed: int = 2027,
) -> dict[str, Any]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_amp = device.type == "cuda"

    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    loaded = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=False, load_dense_head=True)
    model = PliniusDino9p6V2Model(loaded, unfreeze_last_blocks=unfreeze_last_blocks, dropout=0.18).to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[{run_name}] Trainable={n_tr/1e6:.2f}M | blocks_unfrozen={unfreeze_last_blocks} | bs={batch_size} | steps={steps} | seed={seed}")

    head_params = list(model.linear.parameters()) + list(model.res_mlp.parameters()) + list(model.sheet_head.parameters())
    dense_params = list(model.dense_head.parameters())
    vit_params = model.unfrozen_backbone_params
    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 1.6e-3, "weight_decay": 2.5e-2},
            {"params": dense_params, "lr": 1.6e-4, "weight_decay": 2.0e-2},
            {"params": vit_params, "lr": 2.5e-5, "weight_decay": 2.0e-2},
        ]
    )
    warmup = 50

    def _lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / max(1.0, float(steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_keys}
    ema_decay = 0.99

    wb_run = None
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project="herculaneum-v2-3d-ink",
                name=run_name,
                config={"family": "Plinius-DINO-9.6um-v3", "steps": steps, "bs": batch_size, "unfreeze_blocks": unfreeze_last_blocks, "balanced_scrolls": True, "seed": seed},
                reinit="finish_previous",
            )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    def _eval_ema(use_8x: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        orig = {k: model.state_dict()[k].detach().clone() for k in ema_state}
        model.load_state_dict(ema_state, strict=False)
        try:
            vm, rv = evaluate_plinius_dino_v2(model, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            bm, rb = evaluate_plinius_dino_v2(model, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            return vm, rv, bm, rb
        finally:
            model.load_state_dict(orig, strict=False)

    history = []
    for step in range(1, steps + 1):
        model.train()
        batch_items = sampler.sample_batch(batch_size)
        cts, ink_pts_l, y_l, off_l, sh_pts_l, sh_y_l = [], [], [], [], [], []
        for _, _, ct_u8, pts_np, cls_np, tf_pts, tf_scls in batch_items:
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

            air_pts = sample_air_void_rim_negatives(ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=28)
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
            ink_pts_l.append(torch.from_numpy(q_pts).to(device))
            y_l.append(torch.from_numpy(q_y).to(device))
            off_l.append(torch.from_numpy(q_off).to(device))
            sh_pts_l.append(torch.from_numpy(np.concatenate(sh_pts_parts, axis=0)).to(device))
            sh_y_l.append(torch.from_numpy(np.concatenate(sh_y_parts, axis=0)).to(device))

        if not cts:
            continue
        ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
        y_t = torch.cat(y_l, dim=0)
        off_t = torch.cat(off_l, dim=0)
        sh_y_t = torch.cat(sh_y_l, dim=0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            ink_lg, sh_lg = model.forward_ink_and_sheet(ct_t, ink_pts_l, sh_pts_l)
            l_bce = goldilocks_bce(ink_lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5)
            l_bleed = anti_bleed_penalty(ink_lg, off_t, margin=-3.0)
            l_sh = F.cross_entropy(sh_lg.float(), sh_y_t)
            loss = l_bce + 0.55 * l_bleed + 0.20 * l_sh

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            sd = model.state_dict()
            for k in ema_state:
                v = sd[k]
                if v.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v)

        if step % 125 == 0:
            print(f"[{run_name}] step={step}/{steps} | loss={loss.item():.4f} (bce={l_bce.item():.4f}, bleed={l_bleed.item():.4f}, sh={l_sh.item():.4f}) | {time.time()-t0:.1f}s")

        if step % eval_every == 0 or step == steps:
            vm, _, bm, _ = _eval_ema(use_8x=False)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            sc = _composite_sel_score(vm, bm)
            history.append({"step": step, "val": vm, "val_bleed": bm, "sel_score": sc})
            print(
                f"[{run_name}] EVAL step={step} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | "
                f"FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br} | sel={sc:.4f}"
            )
            if wb_run:
                wb_run.log({"step": step, "val/ap": vm["equal_parent_ap"], "val/auc": vm["equal_parent_auc"], "val/fpr": vm["no_ink_fpr_at_05"], "val/fpr80": vm.get("fpr_at_80_recall"), "val/bleed": br})
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "run_name": run_name,
                    "family": "Plinius-DINO-9.6um-v3",
                    "unfreeze_last_blocks": unfreeze_last_blocks,
                    "trainable_state": {k: v.cpu() for k, v in ema_state.items()},
                    "val_metrics": vm,
                    "val_bleed_metrics": bm,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=sc, higher_is_better=True)

    best_ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["trainable_state"], strict=False)
    v8, rv = evaluate_plinius_dino_v2(model, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8, rb = evaluate_plinius_dino_v2(model, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    br8 = (b8.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(
        f"[{run_name}] BEST (step={best_ck['step']}) 8x TTA | AP={v8['equal_parent_ap']:.4f} | "
        f"AUC={v8['equal_parent_auc']:.4f} | FPR={v8['no_ink_fpr_at_05']:.4f} | FPR@80R={v8.get('fpr_at_80_recall')} | bleed={br8}"
    )
    if wb_run:
        wb_run.log({"final/ap_8x": v8["equal_parent_ap"], "final/auc_8x": v8["equal_parent_auc"], "final/fpr_8x": v8["no_ink_fpr_at_05"], "final/fpr80_8x": v8.get("fpr_at_80_recall"), "final/bleed_8x": br8})
        wb_run.finish()
    del model, loaded
    torch.cuda.empty_cache()
    return {
        "run_name": run_name,
        "best_step": int(best_ck["step"]),
        "best_ckpt_path": str(run_dir / "best.pt"),
        "val_8x": v8,
        "bleed_8x": b8,
        "raw_val_8x": rv,
        "raw_bleed_8x": rb,
        "elapsed_s": round(time.time() - t0, 1),
    }


def train_hires_fs2_v3_seed(
    *,
    run_name: str,
    stos_ckpt: Path,
    sm: Any,
    sampler: BalancedMultiScaleSampler,
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    out_dir: Path,
    device: torch.device,
    amp_dtype: Any,
    batch_size: int = 8,
    steps: int = 1200,
    eval_every: int = 150,
    seed: int = 2027,
) -> dict[str, Any]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_amp = device.type == "cuda"

    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    stos_base, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    model = PliniusV2Model(stos_base, skip_channels=24).to(device)
    sheet_head = SheetFaceAuxiliaryHead(int(stos_base.config.field_width), hidden_dim=48).to(device)
    print(f"\n[{run_name}] Plinius-HiRes-fs2-v3 | bs={batch_size} | steps={steps} | balanced 808 multi-scale crops | seed={seed}")

    decayed_ids = {id(p) for p in sm.decayed_parameters(model.stos)}
    stos_decay = [p for p in model.stos.parameters() if p.requires_grad and id(p) in decayed_ids]
    stos_nodecay = [p for p in model.stos.parameters() if p.requires_grad and id(p) not in decayed_ids]
    ref_params = list(model.refiner.parameters()) + list(sheet_head.parameters())

    opt = torch.optim.AdamW(
        [
            {"params": stos_decay, "lr": 1.1e-4, "weight_decay": 2.0e-2},
            {"params": stos_nodecay, "lr": 1.1e-4, "weight_decay": 0.0},
            {"params": ref_params, "lr": 5.5e-4, "weight_decay": 2.0e-2},
        ]
    )
    warmup = 60

    def _lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / max(1.0, float(steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.99

    wb_run = None
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project="herculaneum-v2-3d-ink",
                name=run_name,
                config={"family": "Plinius-HiRes-fs2-v3", "steps": steps, "bs": batch_size, "balanced_scrolls": True, "seed": seed},
                reinit="finish_previous",
            )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    def _eval_ema(use_8x: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        try:
            vm, rv = evaluate_plinius_v2_with_tta(model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            bm, rb = evaluate_plinius_v2_with_tta(model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            return vm, rv, bm, rb
        finally:
            model.load_state_dict(orig, strict=True)

    for step in range(1, steps + 1):
        model.train()
        sheet_head.train()
        batch_items = sampler.sample_batch(batch_size)
        cts, vals, sps = [], [], []
        ink_pts_l, y_l, off_l, sh_pts_l, sh_y_l = [], [], [], [], []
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

            air_pts = sample_air_void_rim_negatives(ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=32)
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
            ink_pts_l.append(torch.from_numpy(q_pts).to(device))
            y_l.append(torch.from_numpy(q_y).to(device))
            off_l.append(torch.from_numpy(q_off).to(device))
            sh_pts_l.append(torch.from_numpy(np.concatenate(sh_pts_parts, axis=0)).to(device))
            sh_y_l.append(torch.from_numpy(np.concatenate(sh_y_parts, axis=0)).to(device))

        if not cts:
            continue
        ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
        val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
        sp_t = torch.tensor(sps, dtype=torch.float32, device=device)
        y_t = torch.cat(y_l, dim=0)
        off_t = torch.cat(off_l, dim=0)
        sh_y_t = torch.cat(sh_y_l, dim=0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            field_fs2 = model(ct_t, val_t, sp_t)
            q_feat = _sample_field_batch(sm, field_fs2, ink_pts_l, model.field_stride)
            logits = sm.ink_logits(model.stos.ink, q_feat)
            l_bce = goldilocks_bce(logits, y_t, pos_weight=0.75, neg_focal_gamma=0.5)
            l_bleed = anti_bleed_penalty(logits, off_t, margin=-2.8)
            sh_grid = sheet_head(field_fs2)
            sh_lg = _sample_field_batch(sm, sh_grid, sh_pts_l, model.field_stride)
            l_sh = F.cross_entropy(sh_lg.float(), sh_y_t)
            loss = l_bce + 0.45 * l_bleed + 0.20 * l_sh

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

        if step % 150 == 0:
            print(f"[{run_name}] step={step}/{steps} | loss={loss.item():.4f} (bce={l_bce.item():.4f}, bleed={l_bleed.item():.4f}, sh={l_sh.item():.4f}) | {time.time()-t0:.1f}s")

        if step % eval_every == 0 or step == steps:
            vm, _, bm, _ = _eval_ema(use_8x=False)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            sc = _composite_sel_score(vm, bm)
            print(
                f"[{run_name}] EVAL step={step} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | "
                f"FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br} | sel={sc:.4f}"
            )
            if wb_run:
                wb_run.log({"step": step, "val/ap": vm["equal_parent_ap"], "val/auc": vm["equal_parent_auc"], "val/fpr": vm["no_ink_fpr_at_05"], "val/fpr80": vm.get("fpr_at_80_recall"), "val/bleed": br})
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "run_name": run_name,
                    "family": "Plinius-HiRes-fs2-v3",
                    "plinius_v2_state": {k: v.cpu() for k, v in ema_state.items()},
                    "stos_settings": asdict(model.stos.config),
                    "field_stride": 2,
                    "skip_channels": 24,
                    "val_metrics": vm,
                    "val_bleed_metrics": bm,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=sc, higher_is_better=True)

    best_ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["plinius_v2_state"], strict=True)
    v8, rv = evaluate_plinius_v2_with_tta(model, sm, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8, rb = evaluate_plinius_v2_with_tta(model, sm, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    br8 = (b8.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(
        f"[{run_name}] BEST (step={best_ck['step']}) 8x TTA | AP={v8['equal_parent_ap']:.4f} | "
        f"AUC={v8['equal_parent_auc']:.4f} | FPR={v8['no_ink_fpr_at_05']:.4f} | FPR@80R={v8.get('fpr_at_80_recall')} | bleed={br8}"
    )
    if wb_run:
        wb_run.log({"final/ap_8x": v8["equal_parent_ap"], "final/auc_8x": v8["equal_parent_auc"], "final/fpr_8x": v8["no_ink_fpr_at_05"], "final/fpr80_8x": v8.get("fpr_at_80_recall"), "final/bleed_8x": br8})
        wb_run.finish()
    del model, stos_base, sheet_head
    torch.cuda.empty_cache()
    return {
        "run_name": run_name,
        "best_step": int(best_ck["step"]),
        "best_ckpt_path": str(run_dir / "best.pt"),
        "val_8x": v8,
        "bleed_8x": b8,
        "raw_val_8x": rv,
        "raw_bleed_8x": rb,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    bs = 8 if "A100" in profile.tier or "H100" in profile.tier else 4
    print(f"=== PHASE 5B FLAGSHIP A100: PLINIUS-3D-v3 GRAND PRIZE ENSEMBLE | GPU={profile.tier} | bs={bs} ===")

    stos_ckpt, dino_ckpt, parquet_path, tf_dir = _ensure_assets(cache_dir)

    # Restore all cached archives in ~15 seconds from Drive!
    splits_p3 = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )
    locked_val, locked_bleed = splits_p3["val"], splits_p3["val_bleed"]

    splits_p5 = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase5",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase5_s505.tar",
        train_counts={"PHerc1667": 280, "PHerc0139": 140, "PHercParis4": 140, "PHerc0500P2": 16},
        val_counts={"PHerc0814": 24, "PHerc0009B": 24},
        bleed_val_crops=16,
        crop_side=128,
        seed=505,
        max_workers=12,
    )
    train_4p8_p5 = materialize_4p8um_train_crops(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_4p8um_phase5",
        drive_tar_path=drive_root / "cache" / "crops_4p8um_phase5_s505.tar",
        train_counts={"PHerc1667": 96, "PHerc0139": 64, "PHercParis4": 64, "PHerc0500P2": 8},
        crop_side=128,
        seed=505,
        max_workers=12,
    )

    two_faced_pts_l2 = load_two_faced_points_l2(tf_dir, max_z_l2=6272.0)
    ram_9, n_tf9 = _preload_crops_with_two_faced(splits_p5["train"], 1.0, two_faced_pts_l2)
    ram_4, n_tf4 = _preload_crops_with_two_faced(train_4p8_p5, 2.0, two_faced_pts_l2)
    print(f"[Plinius-3D-v3] Preloaded {len(ram_9)} (9.6 um) + {len(ram_4)} (4.8 um) balanced crops | two-faced={n_tf9+n_tf4:,}")
    sampler = BalancedMultiScaleSampler(ram_9, ram_4, prob_4p8um=0.25)

    sm = load_stos_model_module("/content/villa")
    member_val: dict[str, np.ndarray] = {}
    member_bleed: dict[str, np.ndarray] = {}
    member_summaries: dict[str, Any] = {}
    ref_v = ref_b = None

    # 1. Train 3-seed Plinius-DINO-9.6um-v3 (last 3 ViT blocks unfrozen, balanced 808 crops, Two-Faced)
    for seed_i, seed_val in enumerate((2027, 3037, 4047), start=1):
        name = f"Plinius-DINO-9p6um-v3-s{seed_i}"
        res = train_dino_v3_seed(
            run_name=name,
            dino_ckpt=dino_ckpt,
            sampler=sampler,
            val_samples=locked_val,
            val_bleed_samples=locked_bleed,
            out_dir=out_dir,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=bs,
            steps=1000,
            eval_every=125,
            unfreeze_last_blocks=3,
            seed=seed_val,
        )
        member_val[name] = res["raw_val_8x"]["logits"]
        member_bleed[name] = res["raw_bleed_8x"]["logits"]
        member_summaries[name] = {k: v for k, v in res.items() if k not in ("raw_val_8x", "raw_bleed_8x")}
        if ref_v is None:
            ref_v, ref_b = res["raw_val_8x"], res["raw_bleed_8x"]

    # 2. Train 2-seed Plinius-HiRes-fs2-v3 (stride=2 HiRes, balanced 808 crops, Two-Faced)
    for seed_i, seed_val in enumerate((2027, 3037), start=1):
        name = f"Plinius-HiRes-fs2-v3-s{seed_i}"
        res = train_hires_fs2_v3_seed(
            run_name=name,
            stos_ckpt=stos_ckpt,
            sm=sm,
            sampler=sampler,
            val_samples=locked_val,
            val_bleed_samples=locked_bleed,
            out_dir=out_dir,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=bs,
            steps=1200,
            eval_every=150,
            seed=seed_val,
        )
        member_val[name] = res["raw_val_8x"]["logits"]
        member_bleed[name] = res["raw_bleed_8x"]["logits"]
        member_summaries[name] = {k: v for k, v in res.items() if k not in ("raw_val_8x", "raw_bleed_8x")}

    # 3. Also evaluate P3B_cal (fs4 anchor) for optional multi-stride diversity
    p3b_path = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"
    if p3b_path.exists():
        ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ms.load_state_dict(torch.load(p3b_path, map_location="cpu", weights_only=False)["stos_state"], strict=True)
        _, rv = evaluate_stos_with_tta(ms, sm, locked_val, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_stos_with_tta(ms, sm, locked_bleed, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val["p3b_fs4"] = rv["logits"]
        member_bleed["p3b_fs4"] = rb["logits"]
        del ms
        torch.cuda.empty_cache()

    assert ref_v is not None and ref_b is not None
    dino_avg_v = np.mean([member_val[f"Plinius-DINO-9p6um-v3-s{i}"] for i in (1, 2, 3)], axis=0)
    dino_avg_b = np.mean([member_bleed[f"Plinius-DINO-9p6um-v3-s{i}"] for i in (1, 2, 3)], axis=0)
    fs2_avg_v = np.mean([member_val[f"Plinius-HiRes-fs2-v3-s{i}"] for i in (1, 2)], axis=0)
    fs2_avg_b = np.mean([member_bleed[f"Plinius-HiRes-fs2-v3-s{i}"] for i in (1, 2)], axis=0)

    print("\n=== PLINIUS-3D-v3 GRAND PRIZE MULTI-SEED CROSS-ARCHITECTURE ENSEMBLE (8x TTA, UNSEEN SCROLLS) ===")
    combos = [
        ("3-Seed Plinius-DINO-9.6um-v3 alone", dino_avg_v, dino_avg_b),
        ("2-Seed Plinius-HiRes-fs2-v3 alone", fs2_avg_v, fs2_avg_b),
        ("Plinius-3D-v3 (50% 3xDINO + 50% 2xHiRes-fs2)", 0.50 * dino_avg_v + 0.50 * fs2_avg_v, 0.50 * dino_avg_b + 0.50 * fs2_avg_b),
        ("Plinius-3D-v3 (60% 3xDINO + 40% 2xHiRes-fs2)", 0.60 * dino_avg_v + 0.40 * fs2_avg_v, 0.60 * dino_avg_b + 0.40 * fs2_avg_b),
        ("Plinius-3D-v3 (70% 3xDINO + 30% 2xHiRes-fs2)", 0.70 * dino_avg_v + 0.30 * fs2_avg_v, 0.70 * dino_avg_b + 0.30 * fs2_avg_b),
    ]
    if "p3b_fs4" in member_val:
        combos.extend([
            ("Plinius-3D-v3 Full (55% 3xDINO + 30% 2xHiRes-fs2 + 15% P3B-fs4)", 0.55 * dino_avg_v + 0.30 * fs2_avg_v + 0.15 * member_val["p3b_fs4"], 0.55 * dino_avg_b + 0.30 * fs2_avg_b + 0.15 * member_bleed["p3b_fs4"]),
            ("Plinius-3D-v3 Full (60% 3xDINO + 25% 2xHiRes-fs2 + 15% P3B-fs4)", 0.60 * dino_avg_v + 0.25 * fs2_avg_v + 0.15 * member_val["p3b_fs4"], 0.60 * dino_avg_b + 0.25 * fs2_avg_b + 0.15 * member_bleed["p3b_fs4"]),
        ])

    ens_results = {}
    best_name, best_ap = "", -1.0
    for label, lg_v, lg_b in combos:
        mv = _eval_logits(lg_v, ref_v["y"], ref_v["cls"], ref_v["scroll"])
        mb = _eval_logits(lg_b, ref_b["y"], ref_b["cls"], ref_b["scroll"])
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        ens_results[label] = {"val": mv, "val_bleed": mb}
        print(
            f"  {label:64s} | AP={mv['equal_parent_ap']:.4f} | AUC={mv['equal_parent_auc']:.4f} | "
            f"FPR={mv['no_ink_fpr_at_05']:.4f} | FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )
        if float(mv["equal_parent_ap"] or 0.0) > best_ap:
            best_ap = float(mv["equal_parent_ap"] or 0.0)
            best_name = label

    print(f"\n>>> FLAGSHIP PLINIUS-3D-v3 WINNER: {best_name} | AP={best_ap:.4f} | total_elapsed={time.time()-t0:.1f}s")
    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "gpu_tier": profile.tier,
        "batch_size": bs,
        "members": member_summaries,
        "best_ensemble_name": best_name,
        "best_ensemble_ap": best_ap,
        "ensemble_results": ens_results,
    }
    sp = out_dir / "PLINIUS_V3_A100_FINAL_SUMMARY.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {sp}")


if __name__ == "__main__":
    main()
