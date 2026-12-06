"""Phase 4D Entrypoint: Plinius-DINO-9.6um (End-to-End Fine-Tuned DINOVOL-9.6um PointDenseHead + Top ViT Blocks).

Phase 4C proved that frozen `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`, embed_dim=288,
PointDenseHead=True, 640-d) crushed DINOVOL-8um by +0.21 AP (0.6914 vs 0.4802 from a single linear layer)
and pushed our Plinius-3D ensemble past 0.8006 AP (0.0000 blank-papyrus FPR) on hard unseen scrolls!

Phase 4D upgrades this 3D Vision Transformer branch into a first-class Plinius family member:
1. Fine-tunes `PointDenseHead` (lr=2e-4) + top-2 ViT blocks + `norm` (lr=3e-5) + lightweight MLP/linear
   ink head on 256 (9.6 um) + 120 (4.8 um) multi-scale crops with 48-symmetry 3D cube augmentation,
   Goldilocks BCE (`pos_weight=0.70, neg_focal_gamma=0.5`), online air-void-rim negatives, anti-bleed
   margin loss, and EMA (`0.985`).
2. Evaluates `Plinius-DINO-9.6um` under 8x 3D Reflection TTA on unseen scrolls (`PHerc0814` + `PHerc0009B`)
   and Z-disjoint `PHerc1667` anti-bleed holdout.
3. Combines our two genuinely distinct 3D architectures (`Plinius-HiRes-fs2` + `P3B_cal` CNN family AND
   `Plinius-DINO-9.6um` 3D ViT family) and saves the checkpoint + summary to Drive & W&B.
"""
from __future__ import annotations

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
from torch import nn

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.catalog import FRONTIER_MODELS
from herculaneum_v2.colab_runtime import AtomicCheckpointManager, select_gpu_profile
from herculaneum_v2.dinostos import anti_bleed_penalty
from herculaneum_v2.dinovol_loader import LoadedDinovol, load_dinovol_backbone
from herculaneum_v2.metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from herculaneum_v2.phase3_pipeline import (
    FLIP_COMBINATIONS_8X,
    evaluate_stos_with_tta,
    materialize_phase3_dataset,
)
from herculaneum_v2.plinius import sample_air_void_rim_negatives
from herculaneum_v2.plinius_v2 import (
    PliniusV2Model,
    evaluate_plinius_v2_with_tta,
    goldilocks_bce,
    materialize_4p8um_train_crops,
)
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import CropSample, _augment_3d_crop


class PliniusDino9p6Model(nn.Module):
    """Fine-tunable 3D ViT + PointDenseHead ink detector built on DINOVOL-9.6um (PR #2836 compliant)."""

    def __init__(self, loaded: LoadedDinovol, unfreeze_last_blocks: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        if loaded.dense_head is None:
            raise RuntimeError("PliniusDino9p6Model requires a DINOVOL checkpoint with dense_head enabled")
        self.backbone = loaded.backbone
        self.dense_head = loaded.dense_head
        self.patch_size = loaded.patch_size
        self.in_dim = int(loaded.ink_dim + loaded.obj_dim + loaded.trunk_dim + loaded.embed_dim)

        # Freeze entire backbone first, then selectively unfreeze last N ViT blocks + final norms
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.dense_head.parameters():
            p.requires_grad_(True)

        self.unfrozen_backbone_params: list[nn.Parameter] = []
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is not None and unfreeze_last_blocks > 0:
            # Handle flat ModuleList or chunked ModuleList (DINOv2 block chunks)
            flat_blocks = list(blocks)
            for blk in flat_blocks[-unfreeze_last_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
                    self.unfrozen_backbone_params.append(p)
        for attr in ("norm", "fc_norm"):
            mod = getattr(self.backbone, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    self.unfrozen_backbone_params.append(p)

        # Residual linear + light bottleneck head (starts near pure linear stability)
        self.linear = nn.Linear(self.in_dim, 1)
        self.res_mlp = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Dropout(dropout),
            nn.Linear(self.in_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

    def forward_points(self, ct_BDHW: torch.Tensor, pts_list: list[torch.Tensor]) -> torch.Tensor:
        """Forward raw [0,1] CT crops [B, D, H, W] and list of [P_b, 3] zyx query coordinates."""
        B, D, H, W = ct_BDHW.shape
        pz, py, px = self.patch_size
        token_shape = (D // pz, H // py, W // px)
        x = ct_BDHW.float().unsqueeze(1)  # raw [0, 1] CT (proven +0.07 AUC over zscore!)

        captured_trunk: list[torch.Tensor] = []

        def _trunk_hook(_mod: Any, _inp: Any, output: torch.Tensor) -> None:
            captured_trunk.append(output)

        handle = self.dense_head.trunk_norm.register_forward_hook(_trunk_hook)
        try:
            out = self.backbone.forward_features(x)
            skips = out["embed_skips"]
            patch_tokens = out.get("x_norm_patchtokens")
            if patch_tokens is None:
                patch_tokens = out.get("patch_tokens")
            if patch_tokens is None:
                n_patches = token_shape[0] * token_shape[1] * token_shape[2]
                full = out.get("x_prenorm") or out.get("x_norm")
                patch_tokens = full[:, -n_patches:, :]
            token_grid = patch_tokens.reshape(B, *token_shape, patch_tokens.shape[-1])

            feats = []
            for k, pts in enumerate(pts_list):
                captured_trunk.clear()
                pts_b = pts.unsqueeze(0).to(device=ct_BDHW.device, dtype=torch.float32)
                skips_k = [s[k : k + 1] for s in skips]
                res_k = self.dense_head.forward_points(
                    token_grid[k : k + 1],
                    skips_k,
                    pts_b,
                    (D, H, W),
                )
                parts = [res_k["ink"][0], res_k["dense"][0]]
                if captured_trunk:
                    parts.append(captured_trunk[-1][0])
                parts.append(res_k["tokens"][0])
                feats.append(torch.cat(parts, dim=-1))
        finally:
            handle.remove()

        all_f = torch.cat(feats, dim=0)
        return (self.linear(all_f) + self.res_mlp(all_f)).squeeze(-1)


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


def evaluate_plinius_dino_with_tta(
    model: PliniusDino9p6Model,
    samples: list[CropSample],
    *,
    device: torch.device,
    amp_dtype: Any,
    use_8x_tta: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    flips = FLIP_COMBINATIONS_8X if use_8x_tta else ((False, False, False),)
    all_lg, all_y, all_cls, all_sc = [], [], [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            if pts_np.shape[0] == 0:
                continue
            side = ct_u8.shape[0]
            ct_base = ct_u8.astype(np.float32) / 255.0
            lg_acc = None
            for fz, fy, fx in flips:
                ct_f, pts_f = ct_base, pts_np.copy()
                for axis, do_flip in enumerate((fz, fy, fx)):
                    if do_flip:
                        ct_f = np.flip(ct_f, axis=axis)
                        pts_f[:, axis] = (side - 1.0) - pts_f[:, axis]
                ct_t = torch.from_numpy(ct_f.copy()).unsqueeze(0).to(device)
                pts_t = torch.from_numpy(pts_f).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg = model.forward_points(ct_t, [pts_t])
                lg_acc = lg.float() if lg_acc is None else (lg_acc + lg.float())
            all_lg.append((lg_acc / float(len(flips))).cpu().numpy())
            all_y.append((cls_np == 1).astype(np.int32))
            all_cls.append(cls_np.astype(np.int16))
            all_sc.extend([s.scroll] * len(cls_np))

    logits_np = np.concatenate(all_lg, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    cls_np = np.concatenate(all_cls, axis=0)
    sc_np = np.asarray(all_sc)
    return _eval_logits(logits_np, y_np, cls_np, sc_np), {
        "logits": logits_np,
        "y": y_np,
        "cls": cls_np,
        "scroll": sc_np,
    }


def main() -> None:
    t0 = time.time()
    seed = 2027
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase4d_plinius_dino9p6"
    run_dir = out_dir / "Plinius-DINO-9p6um-v1"
    run_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    stos_ckpt = ckpt_dir / "stos-25.57m-linear-fs4.pt"
    pin = FRONTIER_MODELS["dinovol_9p6um"]
    dino_ckpt = ckpt_dir / pin.filename
    if not dino_ckpt.exists():
        from huggingface_hub import hf_hub_download  # type: ignore

        hf_hub_download(
            repo_id=pin.repo_id,
            filename=pin.filename,
            local_dir=str(ckpt_dir),
            token=os.environ.get("HF_TOKEN"),
        )

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    print(f"=== PHASE 4D: PLINIUS-DINO-9.6um END-TO-END FINE-TUNE | GPU={profile.tier} ===")

    splits_9um = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )
    train_4p8um = materialize_4p8um_train_crops(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_4p8um_train",
        drive_tar_path=drive_root / "cache" / "crops_4p8um_train_s202.tar",
        train_counts={"PHerc1667": 48, "PHerc0139": 32, "PHercParis4": 32, "PHerc0500P2": 8},
        crop_side=128,
        seed=202,
        max_workers=8,
    )

    loaded = load_dinovol_backbone(
        dino_ckpt, device=device, villa_root="/content/villa", freeze=False, load_dense_head=True
    )
    model = PliniusDino9p6Model(loaded, unfreeze_last_blocks=2, dropout=0.15).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[Plinius-DINO-9.6um] Trainable params: {n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M | in_dim={model.in_dim}")

    def _preload(samples: list[CropSample]) -> list[Any]:
        res = []
        for s in samples:
            d = np.load(s.crop_path)
            res.append((s.scroll, d["ct_u8"], d["pts_zyx"], d["cls_id"]))
        return res

    ram_9um = _preload(splits_9um["train"])
    ram_4p8um = _preload(train_4p8um)
    print(f"[Plinius-DINO-9.6um] Preloaded {len(ram_9um)} (9.6 um) + {len(ram_4p8um)} (4.8 um) crops")

    # Separate LRs: gentle on top ViT blocks (2.5e-5), moderate on PointDenseHead (1.5e-4), faster on ink head (1.5e-3)
    head_params = list(model.linear.parameters()) + list(model.res_mlp.parameters())
    dense_params = list(model.dense_head.parameters())
    vit_params = model.unfrozen_backbone_params
    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 1.5e-3, "weight_decay": 2e-2},
            {"params": dense_params, "lr": 1.5e-4, "weight_decay": 1.5e-2},
            {"params": vit_params, "lr": 2.5e-5, "weight_decay": 1.5e-2},
        ]
    )

    steps = 700
    eval_every = 100
    batch_size = 2
    grad_accum = 2  # effective bs = 4
    ema_decay = 0.985
    warmup = 40

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1.0, float(steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    # Track EMA only over trainable + dense_head + head parameters (saves RAM/disk & loads cleanly)
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_keys}

    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    wb_run = None
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project="herculaneum-v2-3d-ink",
                name="Plinius-DINO-9p6um-v1",
                config={
                    "steps": steps,
                    "eff_batch_size": batch_size * grad_accum,
                    "unfreeze_last_blocks": 2,
                    "pos_weight": 0.70,
                    "neg_focal_gamma": 0.5,
                    "prob_4p8um": 0.20,
                    "seed": seed,
                },
                reinit="finish_previous",
            )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    def _apply_ema_and_eval(use_8x: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        orig = {k: model.state_dict()[k].detach().clone() for k in ema_state}
        model.load_state_dict(ema_state, strict=False)
        try:
            vm, rv = evaluate_plinius_dino_with_tta(model, splits_9um["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            bm, rb = evaluate_plinius_dino_with_tta(model, splits_9um["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            return vm, rv, bm, rb
        finally:
            model.load_state_dict(orig, strict=False)

    history = []
    best_score = -1.0
    t_train = time.time()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        tot_bce = 0.0
        tot_bleed = 0.0

        for _ in range(grad_accum):
            batch_items = [
                random.choice(ram_4p8um) if (ram_4p8um and random.random() < 0.20) else random.choice(ram_9um)
                for _ in range(batch_size)
            ]
            cts, pts_list, y_list, off_list = [], [], [], []
            for _, ct_u8, pts_np, cls_np in batch_items:
                ct_aug, val_m, pts_c = _augment_3d_crop(ct_u8, pts_np, full_cube_symmetry=True)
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

                air_pts = sample_air_void_rim_negatives(
                    ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=24
                )
                if air_pts.shape[0] > 0:
                    q_pts = np.concatenate([q_pts, air_pts], axis=0)
                    q_y = np.concatenate([q_y, np.zeros((air_pts.shape[0],), dtype=np.float32)], axis=0)
                    q_off = np.concatenate([q_off, np.ones((air_pts.shape[0],), dtype=bool)], axis=0)

                cts.append(ct_aug)
                pts_list.append(torch.from_numpy(q_pts).to(device))
                y_list.append(torch.from_numpy(q_y).to(device))
                off_list.append(torch.from_numpy(q_off).to(device))

            if not cts:
                continue
            ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
            y_t = torch.cat(y_list, dim=0)
            off_t = torch.cat(off_list, dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                lg = model.forward_points(ct_t, pts_list)
                l_bce = goldilocks_bce(lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5)
                l_bleed = anti_bleed_penalty(lg, off_t, margin=-3.0)
                loss = (l_bce + 0.50 * l_bleed) / float(grad_accum)
            loss.backward()
            tot_loss += float(loss.item())
            tot_bce += float(l_bce.item()) / float(grad_accum)
            tot_bleed += float(l_bleed.item()) / float(grad_accum)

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

        if step % 50 == 0:
            print(
                f"[Plinius-DINO-9.6um] step={step}/{steps} | loss={tot_loss:.4f} "
                f"(bce={tot_bce:.4f}, bleed={tot_bleed:.4f}) | elapsed={time.time()-t_train:.1f}s"
            )
            if wb_run:
                wb_run.log({"step": step, "train/loss": tot_loss, "train/bce": tot_bce, "train/bleed": tot_bleed})

        if step % eval_every == 0 or step == steps:
            vm, _, bm, _ = _apply_ema_and_eval(use_8x=False)
            ap = float(vm["equal_parent_ap"] or 0.0)
            auc = float(vm["equal_parent_auc"] or 0.0)
            fpr = float(vm["no_ink_fpr_at_05"] or 0.0)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            history.append({"step": step, "val": vm, "val_bleed": bm})
            print(
                f"[Plinius-DINO-9.6um] EVAL step={step} | AP={ap:.4f} | AUC={auc:.4f} | "
                f"FPR={fpr:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}"
            )
            if wb_run:
                wb_run.log({"step": step, "val/ap": ap, "val/auc": auc, "val/fpr": fpr, "val/fpr80": vm.get("fpr_at_80_recall"), "val/bleed": br})

            # Composite selection: AP + AUC with mild penalty if FPR > 0.06
            sel_score = 0.60 * ap + 0.40 * auc - 0.15 * max(0.0, fpr - 0.06)
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "trainable_state": {k: v.cpu() for k, v in ema_state.items()},
                    "val_metrics": vm,
                    "val_bleed_metrics": bm,
                    "dino_pin": pin.repo_id + "/" + pin.filename,
                    "unfreeze_last_blocks": 2,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=sel_score, higher_is_better=True)
            if sel_score > best_score:
                best_score = sel_score

    # Final 8x TTA eval on best checkpoint!
    best_ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["trainable_state"], strict=False)
    v8_m, rv_dino = evaluate_plinius_dino_with_tta(model, splits_9um["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_m, rb_dino = evaluate_plinius_dino_with_tta(model, splits_9um["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_r = (b8_m.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(
        f"\n[Plinius-DINO-9.6um] BEST CKPT (step={best_ck['step']}) 8x TTA | "
        f"AP={v8_m['equal_parent_ap']:.4f} | AUC={v8_m['equal_parent_auc']:.4f} | "
        f"FPR={v8_m['no_ink_fpr_at_05']:.4f} | FPR@80R={v8_m.get('fpr_at_80_recall')} | bleed={b8_r}"
    )

    # Free DINOVOL VRAM and evaluate Cross-Architecture Ensemble with Plinius-v2 (fs2) + P3B (fs4)
    del model, loaded
    torch.cuda.empty_cache()

    sm = load_stos_model_module("/content/villa")
    member_val: dict[str, np.ndarray] = {"plinius_dino_9p6": rv_dino["logits"]}
    member_bleed: dict[str, np.ndarray] = {"plinius_dino_9p6": rb_dino["logits"]}

    v2_path = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2" / "best.pt"
    if v2_path.exists():
        stos_base, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(v2_path, map_location="cpu", weights_only=False)
        m2 = PliniusV2Model(stos_base, skip_channels=int(ck.get("skip_channels", 24))).to(device)
        m2.load_state_dict(ck["plinius_v2_state"], strict=True)
        _, rv = evaluate_plinius_v2_with_tta(m2, sm, splits_9um["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_plinius_v2_with_tta(m2, sm, splits_9um["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val["plinius_v2_fs2"] = rv["logits"]
        member_bleed["plinius_v2_fs2"] = rb["logits"]
        del m2, stos_base
        torch.cuda.empty_cache()

    p3b_path = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"
    if p3b_path.exists():
        ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(p3b_path, map_location="cpu", weights_only=False)
        ms.load_state_dict(ck["stos_state"], strict=True)
        _, rv = evaluate_stos_with_tta(ms, sm, splits_9um["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_stos_with_tta(ms, sm, splits_9um["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val["p3b_cal_fs4"] = rv["logits"]
        member_bleed["p3b_cal_fs4"] = rb["logits"]
        del ms
        torch.cuda.empty_cache()

    print("\n=== CROSS-ARCHITECTURE PLINIUS-3D ENSEMBLE (CNN fs2 + CNN fs4 + 3D ViT DINOVOL-9.6um, 8x TTA) ===")
    combos = [
        ("Plinius-DINO-9.6um alone (3D ViT)", {"plinius_dino_9p6": 1.0}),
        ("Plinius-v2 (fs2) + Plinius-DINO-9.6um (50/50)", {"plinius_v2_fs2": 0.50, "plinius_dino_9p6": 0.50}),
        ("P3B (fs4) + Plinius-DINO-9.6um (50/50)", {"p3b_cal_fs4": 0.50, "plinius_dino_9p6": 0.50}),
        ("Trio: v2 + P3B + DINO-9.6um (40/40/20)", {"plinius_v2_fs2": 0.40, "p3b_cal_fs4": 0.40, "plinius_dino_9p6": 0.20}),
        ("Trio: v2 + P3B + DINO-9.6um (35/35/30)", {"plinius_v2_fs2": 0.35, "p3b_cal_fs4": 0.35, "plinius_dino_9p6": 0.30}),
        ("Trio: v2 + P3B + DINO-9.6um (30/30/40)", {"plinius_v2_fs2": 0.30, "p3b_cal_fs4": 0.30, "plinius_dino_9p6": 0.40}),
    ]
    ens_results: dict[str, Any] = {}
    best_name, best_ap = "", -1.0
    for label, weights in combos:
        if not all(k in member_val for k in weights):
            continue
        lg_v = sum(w * member_val[k] for k, w in weights.items())
        lg_b = sum(w * member_bleed[k] for k, w in weights.items())
        mv = _eval_logits(lg_v, rv_dino["y"], rv_dino["cls"], rv_dino["scroll"])
        mb = _eval_logits(lg_b, rb_dino["y"], rb_dino["cls"], rb_dino["scroll"])
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        ens_results[label] = {"weights": weights, "val": mv, "val_bleed": mb}
        print(
            f"  {label:48s} | AP={mv['equal_parent_ap']:.4f} | AUC={mv['equal_parent_auc']:.4f} | "
            f"FPR={mv['no_ink_fpr_at_05']:.4f} | FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )
        if float(mv["equal_parent_ap"] or 0.0) > best_ap:
            best_ap = float(mv["equal_parent_ap"] or 0.0)
            best_name = label

    print(f"\n>>> BEST PHASE 4D CROSS-ARCH ENSEMBLE: {best_name} | AP={best_ap:.4f} | total_elapsed={time.time()-t0:.1f}s")

    if wb_run:
        bm = ens_results[best_name]["val"]
        bb = (ens_results[best_name]["val_bleed"].get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        wb_run.log({
            "final/dino_8x_ap": v8_m["equal_parent_ap"],
            "final/dino_8x_auc": v8_m["equal_parent_auc"],
            "final/dino_8x_fpr": v8_m["no_ink_fpr_at_05"],
            "final/dino_8x_bleed": b8_r,
            "final/best_cross_arch_ap": bm["equal_parent_ap"],
            "final/best_cross_arch_auc": bm["equal_parent_auc"],
            "final/best_cross_arch_fpr": bm["no_ink_fpr_at_05"],
            "final/best_cross_arch_bleed": bb,
        })
        wb_run.finish()

    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "best_dino_step": int(best_ck["step"]),
        "dino_best_8x_tta": v8_m,
        "dino_best_bleed_8x_tta": b8_m,
        "best_ensemble_name": best_name,
        "best_ensemble_ap": best_ap,
        "ensemble_results": ens_results,
        "history": history,
    }
    sp = out_dir / "PLINIUS_DINO_9P6_SUMMARY.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {sp}")


if __name__ == "__main__":
    main()
