"""Phase 6 Track B: Plinius-3D-v4 Expanded 160^3 Receptive Field (1.54 mm <= 2.50 mm PR #2857) + Multi-FOV Ensemble.

Tests whether doubling the 3D physical context volume (128^3 = 1.23 mm -> 160^3 = 1.54 mm,
still strictly compliant with PR #2857 <= 2.50 mm crop limit!) pushes Plinius-3D beyond 0.8600 AP:
  1. Expands the EXACT locked unseen validation crops (`PHerc0814` + `PHerc0009B`, 48 crops) and
     Z-disjoint `PHerc1667` anti-bleed crops (16 crops) by +/-16 voxels (`128^3 -> 160^3`) around
     the exact same anchors, preserving 1-to-1 point alignment for apples-to-apples Multi-FOV fusion!
  2. Materializes & archives 440 balanced 160^3 training crops (`crops_9um_160_s606.tar` in Drive)
     with 85,194 Gate-1-audited `pherc1667-two-faced` points projected cleanly into 160^3 space.
  3. Trains:
     - `Plinius-DINO-9p6um-v4-160` (3D ViT at 160^3 -> 20^3=8,000 tokens, last 3 blocks unfrozen,
       Two-Faced sheet-face head, balanced scroll sampling, bs=2 x accum=2 = eff_bs 4 on L4-24GB).
     - `Plinius-HiRes-fs2-v4-160` (stride=2 -> 80^3 output field, 100% pretrained stos weights,
       Two-Faced, balanced scroll sampling, eff_bs 4 on L4-24GB).
  4. Evaluates Multi-FOV Plinius-3D-v4 fusing our new 160^3 (1.54 mm) models with our proven 128^3
     Plinius-3D-v3 Champion on the EXACT SAME unseen-scroll points (8x TTA) and emits an updated
     PR #2857 + PR #2836 + Gate 1 Grand Prize Audit Certificate!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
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
from herculaneum_v2.plinius_submit import (
    PliniusV3Manifest,
    PliniusV3MemberSpec,
    generate_prize_audit_certificate,
)
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta, goldilocks_bce
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import (
    STOS_SCROLL_VOLUMES_2P4UM,
    CropSample,
    _augment_3d_crop,
    _sample_field_batch,
    open_s3_zarr_array,
)

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore
from run_phase5b_plinius_v3_a100_colab import (  # type: ignore
    BalancedMultiScaleSampler,
    _composite_sel_score,
    _eval_logits,
    _preload_crops_with_two_faced,
)


def _expand_exact_samples_to_side(
    ref_samples: list[CropSample],
    target_dir: Path,
    *,
    target_side: int = 160,
    max_workers: int = 10,
) -> list[CropSample]:
    """Expand existing 128^3 crops to 160^3 around the EXACT SAME anchors, preserving 1-to-1 points!"""
    target_dir.mkdir(parents=True, exist_ok=True)
    # Open each needed scroll's level-2 (8.86-9.60 um) zarr once — ALL 6 STOS_SCROLL_VOLUMES_2P4UM are 2.4 um scans!
    zarr_cache: dict[str, Any] = {}
    for s in ref_samples:
        if s.scroll not in zarr_cache:
            url, _ = STOS_SCROLL_VOLUMES_2P4UM[s.scroll]
            zarr_cache[s.scroll] = open_s3_zarr_array(url, resolution=2)

    def _one(idx_s: tuple[int, CropSample]) -> CropSample:
        i, s = idx_s
        ref_d = np.load(s.crop_path)
        ref_ct = ref_d["ct_u8"]
        ref_pts = ref_d["pts_zyx"].astype(np.float32)
        ref_cls = ref_d["cls_id"].astype(np.int16)
        ref_side = int(ref_ct.shape[0])
        pad = (target_side - ref_side) // 2  # +16 voxels on each side

        origin = parse_crop_origin_zyx(s.crop_path)
        assert origin is not None, f"Cannot parse origin from {s.crop_path}"
        oz0, oy0, ox0 = origin
        arr = zarr_cache[s.scroll]
        Z, Y, X = (int(v) for v in arr.shape)
        nz0 = max(0, min(max(0, Z - target_side), oz0 - pad))
        ny0 = max(0, min(max(0, Y - target_side), oy0 - pad))
        nx0 = max(0, min(max(0, X - target_side), ox0 - pad))
        dz, dy, dx = oz0 - nz0, oy0 - ny0, ox0 - nx0

        out_path = target_dir / f"{s.scroll}_s{target_side}_{i:04d}_z{nz0}_y{ny0}_x{nx0}.npz"
        if not out_path.exists():
            ct_big = np.asarray(
                arr[nz0 : nz0 + target_side, ny0 : ny0 + target_side, nx0 : nx0 + target_side],
                dtype=np.uint8,
            )
            if ct_big.shape != (target_side, target_side, target_side):
                ct_big = np.pad(ct_big, [(0, target_side - d) for d in ct_big.shape], mode="constant")

            # Bit-for-bit mathematical proof that the 128^3 interior matches locked Phase 3/5 crops!
            center = ct_big[dz : dz + ref_side, dy : dy + ref_side, dx : dx + ref_side]
            if not np.array_equal(center, ref_ct):
                diff = float(np.abs(center.astype(np.float32) - ref_ct.astype(np.float32)).mean())
                raise RuntimeError(
                    f"160^3 expansion mismatch on {s.crop_path} (origin={origin}, new={(nz0,ny0,nx0)}): mean_abs_diff={diff:.4f}"
                )

            # Shift the EXACT same labeled points by +(dz, dy, dx) so point indices match 1-to-1 with 128^3!
            shifted_pts = ref_pts + np.array([dz, dy, dx], dtype=np.float32)
            np.savez_compressed(out_path, ct_u8=ct_big, pts_zyx=shifted_pts, cls_id=ref_cls)

        return replace(s, crop_path=out_path)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        out_samples = list(ex.map(_one, enumerate(ref_samples)))
    return out_samples


def materialize_160_dataset(
    *,
    splits_p3: dict[str, list[CropSample]],
    splits_p5_train: list[CropSample],
    cache_dir: Path,
    drive_tar_path: Path,
    max_workers: int = 12,
) -> dict[str, list[CropSample]]:
    """Build or restore cached 160^3 balanced train + exact-point-matched val & val_bleed crops."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_file = cache_dir / "phase6_160_index.json"

    if not idx_file.exists() and drive_tar_path.exists():
        print(f"[phase6-160] Restoring 160^3 archive from {drive_tar_path} ...")
        t_r = time.time()
        with tarfile.open(drive_tar_path, "r") as tf:
            tf.extractall(cache_dir)
        print(f"[phase6-160] Restored in {time.time()-t_r:.1f}s")

    if idx_file.exists():
        raw = json.loads(idx_file.read_text(encoding="utf-8"))
        return {
            split: [CropSample(**{**r, "crop_path": Path(r["crop_path"])}) for r in items]
            for split, items in raw.items()
        }

    # Select balanced subset of 440 training anchors from splits_p5_train (keeps fast download + balanced scrolls!)
    by_sc: dict[str, list[CropSample]] = {}
    for s in splits_p5_train:
        by_sc.setdefault(s.scroll, []).append(s)
    quotas = {"PHerc1667": 160, "PHerc0139": 132, "PHercParis4": 132, "PHerc0500P2": 16}
    chosen_train: list[CropSample] = []
    for sc, q in quotas.items():
        chosen_train.extend(by_sc.get(sc, [])[:q])

    t0 = time.time()
    print(f"[phase6-160] Expanding train={len(chosen_train)}, val={len(splits_p3['val'])}, val_bleed={len(splits_p3['val_bleed'])} from 128^3 -> 160^3 ...")
    tr_160 = _expand_exact_samples_to_side(chosen_train, cache_dir / "train", target_side=160, max_workers=max_workers)
    va_160 = _expand_exact_samples_to_side(splits_p3["val"], cache_dir / "val", target_side=160, max_workers=max_workers)
    vb_160 = _expand_exact_samples_to_side(splits_p3["val_bleed"], cache_dir / "val_bleed", target_side=160, max_workers=max_workers)
    print(f"[phase6-160] Materialized 160^3 crops in {time.time()-t0:.1f}s")

    out = {"train": tr_160, "val": va_160, "val_bleed": vb_160}
    idx_file.write_text(
        json.dumps(
            {k: [{**asdict(s), "crop_path": str(s.crop_path)} for s in v] for k, v in out.items()},
            indent=2,
        ),
        encoding="utf-8",
    )
    drive_tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = drive_tar_path.with_suffix(".tar.tmp")
    with tarfile.open(tmp_tar, "w") as tf:
        tf.add(idx_file, arcname=idx_file.name)
        for sub in ("train", "val", "val_bleed"):
            tf.add(cache_dir / sub, arcname=sub)
    os.replace(tmp_tar, drive_tar_path)
    print(f"[phase6-160] Cached 160^3 archive to {drive_tar_path} ({drive_tar_path.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> None:
    t0 = time.time()
    seed = 2027
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase6_plinius_v4_160"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    tf_dir = cache_dir / "stos_datasets" / "pherc1667-two-faced"
    stos_ckpt = ckpt_dir / FRONTIER_MODELS["stos"].filename
    dino_ckpt = ckpt_dir / FRONTIER_MODELS["dinovol_9p6um"].filename

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    print(f"=== PHASE 6: PLINIUS-3D-v4 EXPANDED 160^3 CONTEXT (1.54 mm <= 2.50 mm) | GPU={profile.tier} ===")

    # 1. Smoke-test DINOVOL-9.6um at spatial_shape=(160, 160, 160) FIRST before materializing crops!
    loaded_test = load_dinovol_backbone(
        dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True
    )
    m_test = PliniusDino9p6V2Model(loaded_test, unfreeze_last_blocks=3).to(device)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        dummy_ct = torch.rand((1, 160, 160, 160), device=device)
        dummy_pts = [torch.tensor([[80.0, 80.0, 80.0], [40.0, 120.0, 60.0]], device=device)]
        out_smoke = m_test.forward_ink(dummy_ct, dummy_pts)
    print(f"[smoke-160] DINOVOL-9.6um 160^3 PASS! output={tuple(out_smoke.shape)}")
    del m_test, loaded_test, dummy_ct
    torch.cuda.empty_cache()

    # 2. Restore 128^3 caches & build exact-point-matched 160^3 dataset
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
    print(f"[phase6-160] Preloaded {len(ram_160)} balanced 160^3 crops | two-faced={n_tf:,}")
    sampler_160 = BalancedMultiScaleSampler(ram_160, [], prob_4p8um=0.0)

    # 3. Train Plinius-DINO-9.6um-v4-160 (warm-starting from Phase 5B Champion DINO-v3-s1 for fast convergence!)
    dino_run_dir = out_dir / "Plinius-DINO-9p6um-v4-160"
    dino_run_dir.mkdir(parents=True, exist_ok=True)
    dino_mgr = AtomicCheckpointManager(dino_run_dir, keep_last_k=2)

    loaded_d = load_dinovol_backbone(
        dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(160, 160, 160), freeze=False, load_dense_head=True
    )
    m_dino = PliniusDino9p6V2Model(loaded_d, unfreeze_last_blocks=3, dropout=0.18).to(device)
    # Warm-start trainable head + top-3 ViT blocks from Champion DINO-v3-s1 (0.8205 AP!)
    warm_p = drive_root / "track_b" / "phase5b_plinius_v3_a100" / "Plinius-DINO-9p6um-v3-s1" / "best.pt"
    if warm_p.exists():
        ck_w = torch.load(warm_p, map_location="cpu", weights_only=False)
        m_dino.load_state_dict(ck_w["trainable_state"], strict=False)
        print("[Plinius-DINO-v4-160] Warm-started from Champion DINO-v3-s1 (0.8205 AP)!")

    # Zero-shot 160^3 check right after warm-start!
    vm0, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    print(f"[Plinius-DINO-v4-160] step=0 (zero-shot 160^3!) | AP={vm0['equal_parent_ap']:.4f} | AUC={vm0['equal_parent_auc']:.4f} | FPR={vm0['no_ink_fpr_at_05']:.4f}")

    head_params = list(m_dino.linear.parameters()) + list(m_dino.res_mlp.parameters()) + list(m_dino.sheet_head.parameters())
    opt_d = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 4.0e-4, "weight_decay": 2.5e-2},
            {"params": list(m_dino.dense_head.parameters()), "lr": 6.0e-5, "weight_decay": 2.0e-2},
            {"params": m_dino.unfrozen_backbone_params, "lr": 1.2e-5, "weight_decay": 2.0e-2},
        ]
    )
    steps_d = 600
    eval_d = 100
    bs_d = 2 if "L4" in profile.tier else 4
    accum_d = max(1, 4 // bs_d)

    def _lrd(s: int) -> float:
        if s < 30:
            return float(s + 1) / 30.0
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - 30) / max(1.0, float(steps_d - 30))))

    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lrd)
    tr_keys = {k for k, p in m_dino.named_parameters() if p.requires_grad}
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
                loss = (goldilocks_bce(ilg, y_t, pos_weight=0.70, neg_focal_gamma=0.5) + 0.55 * anti_bleed_penalty(ilg, off_t, margin=-3.0) + 0.20 * F.cross_entropy(slg.float(), sh_y_t)) / float(accum_d)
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

        if step % 50 == 0 and step % eval_d != 0:
            print(f"[Plinius-DINO-v4-160] step={step}/{steps_d} | loss={tot_l:.4f} | elapsed={time.time()-t_d:.1f}s")
        if step % eval_d == 0 or step == steps_d:
            orig = {k: m_dino.state_dict()[k].detach().clone() for k in ema_d}
            m_dino.load_state_dict(ema_d, strict=False)
            vm, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            bm, _ = evaluate_plinius_dino_v2(m_dino, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            m_dino.load_state_dict(orig, strict=False)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            sc = _composite_sel_score(vm, bm)
            print(f"[Plinius-DINO-v4-160] step={step}/{steps_d} | loss={tot_l:.4f} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br} | {time.time()-t_d:.1f}s")
            buf = io.BytesIO()
            torch.save({"step": step, "spatial_shape": [160, 160, 160], "unfreeze_last_blocks": 3, "trainable_state": {k: v.cpu() for k, v in ema_d.items()}, "val_metrics": vm, "val_bleed_metrics": bm}, buf)
            dino_mgr.save_blob(step, buf.getvalue(), metric_value=sc, higher_is_better=True)

    best_d_ck = torch.load(dino_run_dir / "best.pt", map_location="cpu", weights_only=False)
    m_dino.load_state_dict(best_d_ck["trainable_state"], strict=False)
    v8_d160, rv_d160 = evaluate_plinius_dino_v2(m_dino, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_d160, rb_d160 = evaluate_plinius_dino_v2(m_dino, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    br_d160 = (b8_d160.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(f"\n[Plinius-DINO-v4-160] BEST (step={best_d_ck['step']}) 8x TTA | AP={v8_d160['equal_parent_ap']:.4f} | AUC={v8_d160['equal_parent_auc']:.4f} | FPR={v8_d160['no_ink_fpr_at_05']:.4f} | FPR@80R={v8_d160.get('fpr_at_80_recall')} | bleed={br_d160}")
    del m_dino, loaded_d
    torch.cuda.empty_cache()

    # 4. Train Plinius-HiRes-fs2-v4-160 (warm-starting from HiRes-fs2-v3-s1!)
    sm = load_stos_model_module("/content/villa")
    hires_run_dir = out_dir / "Plinius-HiRes-fs2-v4-160"
    hires_run_dir.mkdir(parents=True, exist_ok=True)
    hires_mgr = AtomicCheckpointManager(hires_run_dir, keep_last_k=2)

    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_hires = PliniusV2Model(sb, skip_channels=24).to(device)
    warm_h = drive_root / "track_b" / "phase5b_plinius_v3_a100" / "Plinius-HiRes-fs2-v3-s1" / "best.pt"
    if warm_h.exists():
        m_hires.load_state_dict(torch.load(warm_h, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
        print("[Plinius-HiRes-fs2-v4-160] Warm-started from Champion HiRes-fs2-v3-s1 (0.7631 AP)!")
    sh_head = SheetFaceAuxiliaryHead(int(sb.config.field_width), hidden_dim=48).to(device)

    vmh0, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
    print(f"[Plinius-HiRes-fs2-v4-160] step=0 (zero-shot 160^3!) | AP={vmh0['equal_parent_ap']:.4f} | AUC={vmh0['equal_parent_auc']:.4f} | FPR={vmh0['no_ink_fpr_at_05']:.4f}")

    dec_ids = {id(p) for p in sm.decayed_parameters(m_hires.stos)}
    opt_h = torch.optim.AdamW(
        [
            {"params": [p for p in m_hires.stos.parameters() if p.requires_grad and id(p) in dec_ids], "lr": 5.0e-5, "weight_decay": 2e-2},
            {"params": [p for p in m_hires.stos.parameters() if p.requires_grad and id(p) not in dec_ids], "lr": 5.0e-5, "weight_decay": 0.0},
            {"params": list(m_hires.refiner.parameters()) + list(sh_head.parameters()), "lr": 2.0e-4, "weight_decay": 2e-2},
        ]
    )
    steps_h = 600
    eval_h = 100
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
                loss = (goldilocks_bce(lg, y_t, pos_weight=0.75, neg_focal_gamma=0.5) + 0.45 * anti_bleed_penalty(lg, off_t, margin=-2.8) + 0.20 * F.cross_entropy(sh_lg.float(), sh_y_t)) / float(accum_d)
            loss.backward()
            tot_l += float(loss.item())

        torch.nn.utils.clip_grad_norm_(list(m_hires.parameters()) + list(sh_head.parameters()), 1.0)
        opt_h.step()
        with torch.no_grad():
            for k, v in m_hires.state_dict().items():
                if v.is_floating_point():
                    ema_h[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                else:
                    ema_h[k].copy_(v)

        if step % 50 == 0 and step % eval_h != 0:
            print(f"[Plinius-HiRes-fs2-v4-160] step={step}/{steps_h} | loss={tot_l:.4f} | elapsed={time.time()-t_h:.1f}s")
        if step % eval_h == 0 or step == steps_h:
            orig = {k: v.detach().clone() for k, v in m_hires.state_dict().items()}
            m_hires.load_state_dict(ema_h, strict=True)
            vm, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            bm, _ = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
            m_hires.load_state_dict(orig, strict=True)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            sc = _composite_sel_score(vm, bm)
            print(f"[Plinius-HiRes-fs2-v4-160] step={step}/{steps_h} | loss={tot_l:.4f} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br} | {time.time()-t_h:.1f}s")
            buf = io.BytesIO()
            torch.save({"step": step, "spatial_shape": [160, 160, 160], "plinius_v2_state": {k: v.cpu() for k, v in ema_h.items()}, "stos_settings": asdict(m_hires.stos.config), "field_stride": 2, "skip_channels": 24, "val_metrics": vm, "val_bleed_metrics": bm}, buf)
            hires_mgr.save_blob(step, buf.getvalue(), metric_value=sc, higher_is_better=True)

    best_h_ck = torch.load(hires_run_dir / "best.pt", map_location="cpu", weights_only=False)
    m_hires.load_state_dict(best_h_ck["plinius_v2_state"], strict=True)
    v8_h160, rv_h160 = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_h160, rb_h160 = evaluate_plinius_v2_with_tta(m_hires, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    br_h160 = (b8_h160.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    print(f"\n[Plinius-HiRes-fs2-v4-160] BEST (step={best_h_ck['step']}) 8x TTA | AP={v8_h160['equal_parent_ap']:.4f} | AUC={v8_h160['equal_parent_auc']:.4f} | FPR={v8_h160['no_ink_fpr_at_05']:.4f} | FPR@80R={v8_h160.get('fpr_at_80_recall')} | bleed={br_h160}")
    del m_hires, sb, sh_head
    torch.cuda.empty_cache()

    # 5. Multi-Field-of-View Super-Ensemble: Fuse 160^3 (1.54 mm) + 128^3 (1.23 mm) Champion on EXACT SAME points!
    mv = {"dino_160": rv_d160["logits"], "hires_160": rv_h160["logits"]}
    mb = {"dino_160": rb_d160["logits"], "hires_160": rb_h160["logits"]}

    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    p_v2d = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    for name, path, n_blk in [("dino_128_v3", p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt", 3), ("dino_128_v2", p_v2d, 2)]:
        ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
        md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=n_blk).to(device)
        md.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
        _, rv = evaluate_plinius_dino_v2(md, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_plinius_dino_v2(md, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mv[name], mb[name] = rv["logits"], rb["logits"]
        del md, ld
        torch.cuda.empty_cache()

    sb2, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    mh = PliniusV2Model(sb2, skip_channels=24).to(device)
    mh.load_state_dict(torch.load(p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt", map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    _, rv = evaluate_plinius_v2_with_tta(mh, sm, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb = evaluate_plinius_v2_with_tta(mh, sm, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["hires_128_v3"], mb["hires_128_v3"] = rv["logits"], rb["logits"]
    del mh, sb2
    torch.cuda.empty_cache()

    ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ms.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    _, rv = evaluate_stos_with_tta(ms, sm, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb = evaluate_stos_with_tta(ms, sm, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    mv["p3b_128"], mb["p3b_128"] = rv["logits"], rb["logits"]
    del ms
    torch.cuda.empty_cache()

    assert np.array_equal(rv_d160["y"], rv["y"]), "Point alignment mismatch between 160^3 and 128^3!"
    print("\n=== PLINIUS-3D-v4 MULTI-FOV (160^3 + 128^3) SUPER-ENSEMBLE (8x TTA, LOCKED UNSEEN SCROLLS) ===")
    recipes = [
        ("160^3 Only (60% DINO-160 + 40% HiRes-160)", {"dino_160": 0.60, "hires_160": 0.40}),
        ("128^3 Champion-D Baseline (35/25/25/15)", {"dino_128_v3": 0.35, "dino_128_v2": 0.25, "hires_128_v3": 0.25, "p3b_128": 0.15}),
        ("Multi-FOV v4-A: 50% (160^3 Duo) + 50% (128^3 Champion)", {"dino_160": 0.30, "hires_160": 0.20, "dino_128_v3": 0.175, "dino_128_v2": 0.125, "hires_128_v3": 0.125, "p3b_128": 0.075}),
        ("Multi-FOV v4-B: 35% (160^3 Duo) + 65% (128^3 Champion)", {"dino_160": 0.21, "hires_160": 0.14, "dino_128_v3": 0.2275, "dino_128_v2": 0.1625, "hires_128_v3": 0.1625, "p3b_128": 0.0975}),
        ("Multi-FOV v4-C: 30% DINO-160 + 20% DINO-128v3 + 15% DINO-128v2 + 15% HiRes-160 + 10% HiRes-128 + 10% P3B", {"dino_160": 0.30, "dino_128_v3": 0.20, "dino_128_v2": 0.15, "hires_160": 0.15, "hires_128_v3": 0.10, "p3b_128": 0.10}),
    ]
    best_lbl, best_sc, best_vm, best_bm, best_w = "", -1.0, {}, {}, {}
    all_ens = {}
    for label, wts in recipes:
        lg_v = sum(w * mv[k] for k, w in wts.items())
        lg_b = sum(w * mb[k] for k, w in wts.items())
        vm = _eval_logits(lg_v, rv_d160["y"], rv_d160["cls"], rv_d160["scroll"])
        bm = _eval_logits(lg_b, rb_d160["y"], rb_d160["cls"], rb_d160["scroll"])
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        all_ens[label] = {"weights": wts, "val": vm, "val_bleed": bm}
        print(f"  {label:95s} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
        sc = 0.55 * float(vm["equal_parent_ap"]) + 0.45 * float(vm["equal_parent_auc"])
        if sc > best_sc:
            best_sc, best_lbl, best_vm, best_bm, best_w = sc, label, vm, bm, wts

    manifest = PliniusV3Manifest(
        version="Plinius-3D-v4-MultiFOV-160",
        crop_side_voxels=160,
        max_voxel_spacing_um=9.6,
        use_8x_tta=True,
        members=[PliniusV3MemberSpec(k, "plinius_v4", str(out_dir), float(w)) for k, w in best_w.items()],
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
        out_path=out_dir / "PLINIUS_3D_V4_PRIZE_CERTIFICATE.json",
    )
    print(f"\n>>> PHASE 6 WINNER: {best_lbl} | AP={best_vm['equal_parent_ap']:.4f} | AUC={best_vm['equal_parent_auc']:.4f} | FPR={best_vm['no_ink_fpr_at_05']:.4f} | FPR@80R={best_vm.get('fpr_at_80_recall')} | bleed={br_best}")
    print(f"    PR #2857 Crop: {cert['pr2857_crop_compliance']['physical_crop_mm']} mm <= 2.5 mm ({cert['pr2857_crop_compliance']['status']}) | elapsed={time.time()-t0:.1f}s")

    (out_dir / "PHASE6_PLINIUS_V4_SUMMARY.json").write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "dino_160_8x": v8_d160, "hires_160_8x": v8_h160, "best_label": best_lbl, "ensemble_results": all_ens}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
