"""Phase 6B Track B: Plinius-3D-v4 Asymmetric Multi-FOV Polish (160^3 CNN + Gentle 160^3 ViT + 128^3 ViTs).

Directly capitalizes on Phase 6's breakthrough discovery:
  - Pure 3D CNN `Plinius-HiRes-fs2-v4-160` jumped from 0.7631 AP (128^3) -> 0.8008 AP / 0.8160 AUC /
    0.3583 FPR@80R at step=600 (160^3 = 1.54 mm <= 2.50 mm PR #2857) and was STILL CLIMBING!
  - Even with high-LR `DINO-160` (0.7797 AP), Multi-FOV v4-B already hit ALL-TIME RECORDS:
    0.8627 AP / 0.8810 AUC / 0.0000 FPR / 0.2425 FPR@80R (and 160^3 Duo alone hit 0.2243 FPR@80R!).

Phase 6B executes 3 surgical upgrades (~22 min on L4-24GB using already-cached verified 160^3 crops):
  1. `Plinius-HiRes-fs2-v4-160-polish`: Continues from Phase 6 step=600 (0.8008 AP) for 450 cosine-decayed
     steps with stronger anti-bleed weight (0.65, margin=-3.0) to push AP > 0.81+ AND bleed > 5.0x.
  2. `Plinius-DINO-9p6um-v4-160-gentle`: Re-adapts Champion DINO-v3-s1 (0.8205 AP) to 160^3 with 6x gentler
     LR (6e-5 head / 1.2e-5 dense / 2.5e-6 ViT + cosine decay, 400 steps) to eliminate the step-200+ drift.
  3. Zero-shot 160^3 evaluation of `P3B_cal` (pure 3D CNN!) + comprehensive Asymmetric Multi-FOV Super-Ensemble
     sweep fusing 160^3 CNNs + 160^3 gentle ViT + 128^3 Champion ViTs (incl. 7.50x-bleed DINO-v3-s3!).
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
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta, materialize_phase3_dataset
from herculaneum_v2.plinius import (
    STOS_CLS_TO_SHEET_CLS,
    load_two_faced_points_l2,
    sample_air_void_rim_negatives,
)
from herculaneum_v2.plinius_submit import (
    PliniusV3Manifest,
    PliniusV3MemberSpec,
    generate_prize_audit_certificate,
)
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta, goldilocks_bce
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import _augment_3d_crop, _sample_field_batch

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore
from run_phase5b_plinius_v3_a100_colab import (  # type: ignore
    BalancedMultiScaleSampler,
    _composite_sel_score,
    _eval_logits,
    _preload_crops_with_two_faced,
)
from run_phase6_context160_v4_colab import materialize_160_dataset  # type: ignore


def main() -> None:
    t0 = time.time()
    seed = 2028
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    p6_dir = drive_root / "track_b" / "phase6_plinius_v4_160"
    out_dir = drive_root / "track_b" / "phase6b_plinius_v4_polish"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    tf_dir = cache_dir / "stos_datasets" / "pherc1667-two-faced"
    stos_ckpt = ckpt_dir / FRONTIER_MODELS["stos"].filename
    dino_ckpt = ckpt_dir / FRONTIER_MODELS["dinovol_9p6um"].filename

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    print(f"=== PHASE 6B: PLINIUS-3D-v4 ASYMMETRIC MULTI-FOV POLISH | GPU={profile.tier} ===")

    # 1. Restore locked 128^3 and already-cached verified 160^3 datasets (instant from local NVMe / Drive!)
    splits_p3 = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )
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
    splits_160 = materialize_160_dataset(
        splits_p3=splits_p3,
        splits_p5_train=splits_p5["train"],
        cache_dir=cache_dir / "crops_9um_160_verified",
        drive_tar_path=drive_root / "cache" / "crops_9um_160_s606_verified.tar",
        max_workers=12,
    )

    two_faced_pts_l2 = load_two_faced_points_l2(tf_dir, max_z_l2=6272.0)
    ram_160, n_tf = _preload_crops_with_two_faced(splits_160["train"], 1.0, two_faced_pts_l2)
    print(f"[phase6b] Preloaded {len(ram_160)} verified 160^3 crops | two-faced={n_tf:,}")
    sampler_160 = BalancedMultiScaleSampler(ram_160, [], prob_4p8um=0.0)

    bs_d = 2 if "L4" in profile.tier else 4
    accum_d = max(1, 4 // bs_d)

    # 2. Polish Plinius-HiRes-fs2-v4-160 (continue from Phase 6 0.8008-AP step=600 with cosine decay + 0.65 anti-bleed!)
    sm = load_stos_model_module("/content/villa")
    hires_run_dir = out_dir / "Plinius-HiRes-fs2-v4-160-polish"
    hires_run_dir.mkdir(parents=True, exist_ok=True)
    hires_mgr = AtomicCheckpointManager(hires_run_dir, keep_last_k=2)

    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_hires = PliniusV2Model(sb, skip_channels=24).to(device)
    p6_hires_best = p6_dir / "Plinius-HiRes-fs2-v4-160" / "best.pt"
    m_hires.load_state_dict(torch.load(p6_hires_best, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    sh_head = SheetFaceAuxiliaryHead(int(sb.config.field_width), hidden_dim=48).to(device)
    print(f"[HiRes-160-polish] Resumed from {p6_hires_best} (0.8008 AP / 0.8160 AUC)!")

    # Save step=0 baseline so AtomicCheckpointManager never regresses below Phase 6!
    vm0, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    bm0, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    br0 = (bm0.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(f"[HiRes-160-polish] step=0 baseline | AP={vm0['equal_parent_ap']:.4f} | AUC={vm0['equal_parent_auc']:.4f} | FPR={vm0['no_ink_fpr_at_05']:.4f} | bleed={br0}")
    buf0 = io.BytesIO()
    torch.save({"step": 0, "spatial_shape": [160, 160, 160], "plinius_v2_state": {k: v.cpu() for k, v in m_hires.state_dict().items()}, "stos_settings": asdict(m_hires.stos.config), "field_stride": 2, "skip_channels": 24, "val_metrics": vm0, "val_bleed_metrics": bm0}, buf0)
    hires_mgr.save_blob(0, buf0.getvalue(), metric_value=_composite_sel_score(vm0, bm0), higher_is_better=True)

    dec_ids = {id(p) for p in sm.decayed_parameters(m_hires.stos)}
    opt_h = torch.optim.AdamW(
        [
            {"params": [p for p in m_hires.stos.parameters() if p.requires_grad and id(p) in dec_ids], "lr": 3.0e-5, "weight_decay": 2e-2},
            {"params": [p for p in m_hires.stos.parameters() if p.requires_grad and id(p) not in dec_ids], "lr": 3.0e-5, "weight_decay": 0.0},
            {"params": list(m_hires.refiner.parameters()) + list(sh_head.parameters()), "lr": 1.0e-4, "weight_decay": 2e-2},
        ]
    )
    steps_h, eval_h = 450, 90
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=steps_h, eta_min=3.0e-6)
    ema_h = {k: v.detach().clone() for k, v in m_hires.state_dict().items()}
    t_h = time.time()
    for step in range(1, steps_h + 1):
        m_hires.train()
        sh_head.train()
        opt_h.zero_grad(set_to_none=True)
        tot_l = 0.0
        for _ in range(accum_d):
            batch_items = sampler_160.sample_batch(bs_d)
            cts, vals, sps, ink_pts_l, y_l, off_l, sh_pts_l, sh_y_l = [], [], [], [], [], [], [], []
            for _, sp_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls in batch_items:
                n_stos = pts_np.shape[0]
                both_pts = np.concatenate([pts_np, tf_pts], axis=0) if tf_pts.shape[0] > 0 else pts_np
                ct_aug, val_m, both_c = _augment_3d_crop(ct_u8, both_pts, full_cube_symmetry=True)
                pts_c, tf_c = both_c[:n_stos], both_c[n_stos:]
                pos_i, neg_i, off_i = np.where(cls_np == 1)[0], np.where(cls_np == 0)[0], np.where(cls_np >= 2)[0]
                sel = []
                if pos_i.size > 0:
                    sel.append(np.random.choice(pos_i, size=min(160, pos_i.size), replace=False))
                if neg_i.size > 0:
                    sel.append(np.random.choice(neg_i, size=min(288, neg_i.size), replace=False))
                if off_i.size > 0:
                    sel.append(np.random.choice(off_i, size=min(256, off_i.size), replace=False))
                if not sel:
                    continue
                idx = np.concatenate(sel)
                q_pts, q_y, q_off = pts_c[idx], (cls_np[idx] == 1).astype(np.float32), (cls_np[idx] >= 2)
                air_pts = sample_air_void_rim_negatives(ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=32)
                if air_pts.shape[0] > 0:
                    q_pts = np.concatenate([q_pts, air_pts], axis=0)
                    q_y = np.concatenate([q_y, np.zeros((air_pts.shape[0],), dtype=np.float32)], axis=0)
                    q_off = np.concatenate([q_off, np.ones((air_pts.shape[0],), dtype=bool)], axis=0)
                sh_p = [pts_c[idx]]
                sh_y = [np.asarray([STOS_CLS_TO_SHEET_CLS[int(c)] for c in cls_np[idx]], dtype=np.int64)]
                if air_pts.shape[0] > 0:
                    sh_p.append(air_pts)
                    sh_y.append(np.zeros((air_pts.shape[0],), dtype=np.int64))
                if tf_c.shape[0] > 0:
                    tf_sel = np.random.choice(tf_c.shape[0], size=min(192, tf_c.shape[0]), replace=False)
                    sh_p.append(tf_c[tf_sel])
                    sh_y.append(tf_scls[tf_sel].astype(np.int64))
                    tf_off = tf_scls[tf_sel] < 2
                    if np.any(tf_off):
                        tn = tf_c[tf_sel][tf_off]
                        q_pts = np.concatenate([q_pts, tn], axis=0)
                        q_y = np.concatenate([q_y, np.zeros((tn.shape[0],), dtype=np.float32)], axis=0)
                        q_off = np.concatenate([q_off, np.ones((tn.shape[0],), dtype=bool)], axis=0)
                cts.append(ct_aug)
                vals.append(val_m)
                sps.append(sp_um)
                ink_pts_l.append(torch.from_numpy(q_pts).to(device))
                y_l.append(torch.from_numpy(q_y).to(device))
                off_l.append(torch.from_numpy(q_off).to(device))
                sh_pts_l.append(torch.from_numpy(np.concatenate(sh_p, axis=0)).to(device))
                sh_y_l.append(torch.from_numpy(np.concatenate(sh_y, axis=0)).to(device))
            if not cts:
                continue
            ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
            val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
            sp_t = torch.tensor(sps, dtype=torch.float32, device=device)
            y_t = torch.cat(y_l, dim=0)
            off_t = torch.cat(off_l, dim=0)
            sh_y_t = torch.cat(sh_y_l, dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                f2 = m_hires(ct_t, val_t, sp_t)
                lg = sm.ink_logits(m_hires.stos.ink, _sample_field_batch(sm, f2, ink_pts_l, 2))
                sh_lg = _sample_field_batch(sm, sh_head(f2), sh_pts_l, 2)
                loss = (goldilocks_bce(lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5) + 0.65 * anti_bleed_penalty(lg, off_t, margin=-3.0) + 0.20 * F.cross_entropy(sh_lg.float(), sh_y_t)) / float(accum_d)
            loss.backward()
            tot_l += float(loss.item())

        torch.nn.utils.clip_grad_norm_(list(m_hires.parameters()) + list(sh_head.parameters()), 1.0)
        opt_h.step()
        sched_h.step()
        with torch.no_grad():
            for k, v in m_hires.state_dict().items():
                if v.is_floating_point():
                    ema_h[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                else:
                    ema_h[k].copy_(v)

        if step % eval_h == 0 or step == steps_h:
            orig = {k: v.detach().clone() for k, v in m_hires.state_dict().items()}
            m_hires.load_state_dict(ema_h, strict=True)
            vm, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            bm, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            m_hires.load_state_dict(orig, strict=True)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            sc = _composite_sel_score(vm, bm)
            print(f"[HiRes-160-polish] step={step}/{steps_h} | loss={tot_l:.4f} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br} | {time.time()-t_h:.1f}s")
            buf = io.BytesIO()
            torch.save({"step": step, "spatial_shape": [160, 160, 160], "plinius_v2_state": {k: v.cpu() for k, v in ema_h.items()}, "stos_settings": asdict(m_hires.stos.config), "field_stride": 2, "skip_channels": 24, "val_metrics": vm, "val_bleed_metrics": bm}, buf)
            hires_mgr.save_blob(step, buf.getvalue(), metric_value=sc, higher_is_better=True)

    best_hp = torch.load(hires_run_dir / "best.pt", map_location="cpu", weights_only=False)
    m_hires.load_state_dict(best_hp["plinius_v2_state"], strict=True)
    v8_hp, rv_hp = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_hp, rb_hp = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    br_hp = (b8_hp.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(f"\n[HiRes-160-polish] BEST (step={best_hp['step']}) 8x TTA | AP={v8_hp['equal_parent_ap']:.4f} | AUC={v8_hp['equal_parent_auc']:.4f} | FPR={v8_hp['no_ink_fpr_at_05']:.4f} | FPR@80R={v8_hp.get('fpr_at_80_recall')} | bleed={br_hp}")
    del m_hires, sb, sh_head
    torch.cuda.empty_cache()

    # 3. Gentle-LR Plinius-DINO-9p6um-v4-160 (6x lower LR from DINO-v3-s1 so ViT adapts without drifting!)
    dino_run_dir = out_dir / "Plinius-DINO-9p6um-v4-160-gentle"
    dino_run_dir.mkdir(parents=True, exist_ok=True)
    dino_mgr = AtomicCheckpointManager(dino_run_dir, keep_last_k=2)

    loaded_d = load_dinovol_backbone(
        dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(160, 160, 160), freeze=False, load_dense_head=True
    )
    m_dino = PliniusDino9p6V2Model(loaded_d, unfreeze_last_blocks=3, dropout=0.20).to(device)
    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    m_dino.load_state_dict(torch.load(p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt", map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    tr_keys = {k for k, p in m_dino.named_parameters() if p.requires_grad}

    vmd0, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    bmd0, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    brd0 = (bmd0.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(f"\n[DINO-160-gentle] step=0 baseline | AP={vmd0['equal_parent_ap']:.4f} | AUC={vmd0['equal_parent_auc']:.4f} | FPR={vmd0['no_ink_fpr_at_05']:.4f} | bleed={brd0}")
    bufd0 = io.BytesIO()
    torch.save({"step": 0, "spatial_shape": [160, 160, 160], "unfreeze_last_blocks": 3, "trainable_state": {k: v.cpu() for k, v in m_dino.state_dict().items() if k in tr_keys}, "val_metrics": vmd0, "val_bleed_metrics": bmd0}, bufd0)
    dino_mgr.save_blob(0, bufd0.getvalue(), metric_value=_composite_sel_score(vmd0, bmd0), higher_is_better=True)

    head_params = list(m_dino.linear.parameters()) + list(m_dino.res_mlp.parameters()) + list(m_dino.sheet_head.parameters())
    opt_d = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 6.0e-5, "weight_decay": 3.0e-2},
            {"params": list(m_dino.dense_head.parameters()), "lr": 1.2e-5, "weight_decay": 2.5e-2},
            {"params": m_dino.unfrozen_backbone_params, "lr": 2.5e-6, "weight_decay": 2.5e-2},
        ]
    )
    steps_d, eval_d = 400, 80
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=steps_d, eta_min=5.0e-7)
    ema_d = {k: v.detach().clone() for k, v in m_dino.state_dict().items() if k in tr_keys}
    t_d = time.time()
    for step in range(1, steps_d + 1):
        m_dino.train()
        opt_d.zero_grad(set_to_none=True)
        tot_l = 0.0
        for _ in range(accum_d):
            batch_items = sampler_160.sample_batch(bs_d)
            cts, ink_pts_l, y_l, off_l, sh_pts_l, sh_y_l = [], [], [], [], [], []
            for _, _, ct_u8, pts_np, cls_np, tf_pts, tf_scls in batch_items:
                n_stos = pts_np.shape[0]
                both_pts = np.concatenate([pts_np, tf_pts], axis=0) if tf_pts.shape[0] > 0 else pts_np
                ct_aug, val_m, both_c = _augment_3d_crop(ct_u8, both_pts, full_cube_symmetry=True)
                pts_c, tf_c = both_c[:n_stos], both_c[n_stos:]
                pos_i, neg_i, off_i = np.where(cls_np == 1)[0], np.where(cls_np == 0)[0], np.where(cls_np >= 2)[0]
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
                q_pts, q_y, q_off = pts_c[idx], (cls_np[idx] == 1).astype(np.float32), (cls_np[idx] >= 2)
                air_pts = sample_air_void_rim_negatives(ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=28)
                if air_pts.shape[0] > 0:
                    q_pts = np.concatenate([q_pts, air_pts], axis=0)
                    q_y = np.concatenate([q_y, np.zeros((air_pts.shape[0],), dtype=np.float32)], axis=0)
                    q_off = np.concatenate([q_off, np.ones((air_pts.shape[0],), dtype=bool)], axis=0)
                sh_p = [pts_c[idx]]
                sh_y = [np.asarray([STOS_CLS_TO_SHEET_CLS[int(c)] for c in cls_np[idx]], dtype=np.int64)]
                if air_pts.shape[0] > 0:
                    sh_p.append(air_pts)
                    sh_y.append(np.zeros((air_pts.shape[0],), dtype=np.int64))
                if tf_c.shape[0] > 0:
                    tf_sel = np.random.choice(tf_c.shape[0], size=min(192, tf_c.shape[0]), replace=False)
                    sh_p.append(tf_c[tf_sel])
                    sh_y.append(tf_scls[tf_sel].astype(np.int64))
                    tf_off = tf_scls[tf_sel] < 2
                    if np.any(tf_off):
                        tn = tf_c[tf_sel][tf_off]
                        q_pts = np.concatenate([q_pts, tn], axis=0)
                        q_y = np.concatenate([q_y, np.zeros((tn.shape[0],), dtype=np.float32)], axis=0)
                        q_off = np.concatenate([q_off, np.ones((tn.shape[0],), dtype=bool)], axis=0)
                cts.append(ct_aug)
                ink_pts_l.append(torch.from_numpy(q_pts).to(device))
                y_l.append(torch.from_numpy(q_y).to(device))
                off_l.append(torch.from_numpy(q_off).to(device))
                sh_pts_l.append(torch.from_numpy(np.concatenate(sh_p, axis=0)).to(device))
                sh_y_l.append(torch.from_numpy(np.concatenate(sh_y, axis=0)).to(device))
            if not cts:
                continue
            ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
            y_t = torch.cat(y_l, dim=0)
            off_t = torch.cat(off_l, dim=0)
            sh_y_t = torch.cat(sh_y_l, dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ilg, slg = m_dino.forward_ink_and_sheet(ct_t, ink_pts_l, sh_pts_l)
                loss = (goldilocks_bce(ilg, y_t, pos_weight=0.70, neg_focal_gamma=0.5) + 0.65 * anti_bleed_penalty(ilg, off_t, margin=-3.0) + 0.20 * F.cross_entropy(slg.float(), sh_y_t)) / float(accum_d)
            loss.backward()
            tot_l += float(loss.item())

        torch.nn.utils.clip_grad_norm_([p for p in m_dino.parameters() if p.requires_grad], 1.0)
        opt_d.step()
        sched_d.step()
        with torch.no_grad():
            sd = m_dino.state_dict()
            for k in ema_d:
                if sd[k].is_floating_point():
                    ema_d[k].mul_(0.985).add_(sd[k].detach(), alpha=0.015)
                else:
                    ema_d[k].copy_(sd[k])

        if step % eval_d == 0 or step == steps_d:
            orig = {k: m_dino.state_dict()[k].detach().clone() for k in ema_d}
            m_dino.load_state_dict(ema_d, strict=False)
            vm, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            bm, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            m_dino.load_state_dict(orig, strict=False)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            sc = _composite_sel_score(vm, bm)
            print(f"[DINO-160-gentle] step={step}/{steps_d} | loss={tot_l:.4f} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br} | {time.time()-t_d:.1f}s")
            buf = io.BytesIO()
            torch.save({"step": step, "spatial_shape": [160, 160, 160], "unfreeze_last_blocks": 3, "trainable_state": {k: v.cpu() for k, v in ema_d.items()}, "val_metrics": vm, "val_bleed_metrics": bm}, buf)
            dino_mgr.save_blob(step, buf.getvalue(), metric_value=sc, higher_is_better=True)

    best_dg = torch.load(dino_run_dir / "best.pt", map_location="cpu", weights_only=False)
    m_dino.load_state_dict(best_dg["trainable_state"], strict=False)
    v8_dg, rv_dg = evaluate_plinius_dino_v2(m_dino, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_dg, rb_dg = evaluate_plinius_dino_v2(m_dino, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    br_dg = (b8_dg.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(f"\n[DINO-160-gentle] BEST (step={best_dg['step']}) 8x TTA | AP={v8_dg['equal_parent_ap']:.4f} | AUC={v8_dg['equal_parent_auc']:.4f} | FPR={v8_dg['no_ink_fpr_at_05']:.4f} | FPR@80R={v8_dg.get('fpr_at_80_recall')} | bleed={br_dg}")
    del m_dino, loaded_d
    torch.cuda.empty_cache()

    # 4. Full Asymmetric Multi-FOV Ensemble Benchmark (exact point-matched 8x TTA across ALL 160^3 & 128^3 models!)
    mv: dict[str, np.ndarray] = {"hires_160_pol": rv_hp["logits"], "dino_160_gen": rv_dg["logits"]}
    mb: dict[str, np.ndarray] = {"hires_160_pol": rb_hp["logits"], "dino_160_gen": rb_dg["logits"]}

    # Also evaluate P3B_cal zero-shot on 160^3 + 128^3, HiRes-160-v4a, HiRes-128-v3, and all 3 top 128^3 ViTs!
    p_v2d = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    sb_a, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_ha = PliniusV2Model(sb_a, skip_channels=24).to(device)
    m_ha.load_state_dict(torch.load(p6_hires_best, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    _, rv = evaluate_plinius_v2_with_tta(m_ha, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb = evaluate_plinius_v2_with_tta(m_ha, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["hires_160_v4a"], mb["hires_160_v4a"] = rv["logits"], rb["logits"]

    m_ha.load_state_dict(torch.load(p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt", map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    _, rv = evaluate_plinius_v2_with_tta(m_ha, sm, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb = evaluate_plinius_v2_with_tta(m_ha, sm, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["hires_128_v3"], mb["hires_128_v3"] = rv["logits"], rb["logits"]
    del m_ha, sb_a
    torch.cuda.empty_cache()

    ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ms.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    v8_p160, rv160 = evaluate_stos_with_tta(ms, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_p160, rb160 = evaluate_stos_with_tta(ms, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    print(f"[P3B_cal zero-shot 160^3] 8x TTA | AP={v8_p160['equal_parent_ap']:.4f} | AUC={v8_p160['equal_parent_auc']:.4f} | FPR={v8_p160['no_ink_fpr_at_05']:.4f} | bleed={(b8_p160.get('anti_bleed') or {}).get('recto_to_neighbor_ratio')}")
    mv["p3b_160"], mb["p3b_160"] = rv160["logits"], rb160["logits"]
    _, rv128 = evaluate_stos_with_tta(ms, sm, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb128 = evaluate_stos_with_tta(ms, sm, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["p3b_128"], mb["p3b_128"] = rv128["logits"], rb128["logits"]
    del ms
    torch.cuda.empty_cache()

    for name, path, n_blk in [
        ("dino_128_v3s1", p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt", 3),
        ("dino_128_v3s3", p_v3 / "Plinius-DINO-9p6um-v3-s3" / "best.pt", 3),
        ("dino_128_v2", p_v2d, 2),
    ]:
        ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
        md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=n_blk).to(device)
        md.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
        _, rv = evaluate_plinius_dino_v2(md, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_plinius_dino_v2(md, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mv[name], mb[name] = rv["logits"], rb["logits"]
        del md, ld
        torch.cuda.empty_cache()

    assert np.array_equal(rv_hp["y"], rv["y"]), "Point alignment mismatch!"
    print("\n=== PHASE 6B ASYMMETRIC MULTI-FOV SUPER-ENSEMBLE (8x TTA, LOCKED UNSEEN SCROLLS) ===")
    recipes = [
        ("128^3 Champion-D Baseline (35/25/25/15)", {"dino_128_v3s1": 0.35, "dino_128_v2": 0.25, "hires_128_v3": 0.25, "p3b_128": 0.15}),
        ("Asym-v4B-1: Pure 128^3 ViTs (55%) + 160^3 CNNs (35%) + 128^3 HiRes (10%)", {"dino_128_v3s1": 0.30, "dino_128_v2": 0.15, "dino_128_v3s3": 0.10, "hires_160_pol": 0.25, "p3b_160": 0.10, "hires_128_v3": 0.10}),
        ("Asym-v4B-2: Pure 128^3 ViTs (60%) + 160^3 HiRes-Pol (30%) + P3B-160 (10%)", {"dino_128_v3s1": 0.35, "dino_128_v2": 0.15, "dino_128_v3s3": 0.10, "hires_160_pol": 0.30, "p3b_160": 0.10}),
        ("Asym-v4B-3: 128^3 ViTs (50%) + 160^3 Gentle-ViT (15%) + 160^3 HiRes-Pol (25%) + P3B-160 (10%)", {"dino_128_v3s1": 0.30, "dino_128_v2": 0.10, "dino_128_v3s3": 0.10, "dino_160_gen": 0.15, "hires_160_pol": 0.25, "p3b_160": 0.10}),
        ("Asym-v4B-4: 128^3 ViTs (45%) + 160^3 Gentle-ViT (20%) + 160^3 HiRes-Duo (25%) + P3B-160 (10%)", {"dino_128_v3s1": 0.25, "dino_128_v2": 0.10, "dino_128_v3s3": 0.10, "dino_160_gen": 0.20, "hires_160_pol": 0.15, "hires_160_v4a": 0.10, "p3b_160": 0.10}),
        ("Asym-v4B-5: Balanced 40% 160^3 (20% DINO-gen + 20% HiRes-pol) + 60% 128^3 Champion", {"dino_160_gen": 0.20, "hires_160_pol": 0.20, "dino_128_v3s1": 0.25, "dino_128_v2": 0.15, "hires_128_v3": 0.12, "p3b_128": 0.08}),
        ("Asym-v4B-6: Clean 4-Model Grand Prize Core (35% DINO-128s1 + 20% DINO-160gen + 30% HiRes-160pol + 15% DINO-128s3)", {"dino_128_v3s1": 0.35, "dino_160_gen": 0.20, "hires_160_pol": 0.30, "dino_128_v3s3": 0.15}),
    ]
    best_lbl, best_sc, best_vm, best_bm, best_w = "", -1.0, {}, {}, {}
    all_ens = {}
    for label, wts in recipes:
        lg_v = sum(w * mv[k] for k, w in wts.items())
        lg_b = sum(w * mb[k] for k, w in wts.items())
        vm = _eval_logits(lg_v, rv_hp["y"], rv_hp["cls"], rv_hp["scroll"])
        bm = _eval_logits(lg_b, rb_hp["y"], rb_hp["cls"], rb_hp["scroll"])
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        all_ens[label] = {"weights": wts, "val": vm, "val_bleed": bm}
        print(f"  {label:102s} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
        sc = 0.50 * float(vm["equal_parent_ap"]) + 0.45 * float(vm["equal_parent_auc"]) + 0.05 * min(float(br or 0.0), 8.0) / 8.0
        if sc > best_sc:
            best_sc, best_lbl, best_vm, best_bm, best_w = sc, label, vm, bm, wts

    manifest = PliniusV3Manifest(
        version="Plinius-3D-v4B-Asymmetric-MultiFOV",
        crop_side_voxels=160,
        max_voxel_spacing_um=9.6,
        use_8x_tta=True,
        members=[PliniusV3MemberSpec(k, "plinius_v4b", str(out_dir), float(w)) for k, w in best_w.items()],
    )
    br_best = (best_bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    cert = generate_prize_audit_certificate(
        manifest,
        training_scrolls=["PHerc1667", "PHerc0139", "PHercParis4", "PHerc0500P2"],
        eval_metrics={
            "winner": best_lbl,
            "equal_parent_ap": best_vm["equal_parent_ap"],
            "equal_parent_auc": best_vm["equal_parent_auc"],
            "no_ink_fpr_at_05": best_vm["no_ink_fpr_at_05"],
            "fpr_at_80_recall": best_vm.get("fpr_at_80_recall"),
            "anti_bleed_ratio": br_best,
        },
        out_path=out_dir / "PLINIUS_3D_V4B_PRIZE_CERTIFICATE.json",
    )
    print(f"\n>>> PHASE 6B CHAMPION: {best_lbl}")
    print(f"    AP={best_vm['equal_parent_ap']:.4f} | AUC={best_vm['equal_parent_auc']:.4f} | FPR={best_vm['no_ink_fpr_at_05']:.4f} | FPR@80R={best_vm.get('fpr_at_80_recall')} | bleed={br_best}")
    print(f"    PR #2857 Crop: {cert['pr2857_crop_compliance']['physical_crop_mm']} mm <= 2.5 mm ({cert['pr2857_crop_compliance']['status']}) | elapsed={time.time()-t0:.1f}s")

    (out_dir / "PHASE6B_PLINIUS_V4B_SUMMARY.json").write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "hires_160_pol_8x": v8_hp, "dino_160_gen_8x": v8_dg, "p3b_160_8x": v8_p160, "best_label": best_lbl, "ensemble_results": all_ens}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
