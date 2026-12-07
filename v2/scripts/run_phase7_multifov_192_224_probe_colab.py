"""Phase 7 Track B: Pushing the Asymmetric Multi-FOV Law to 192^3 (1.84 mm) & 224^3 (2.15 mm <= 2.50 mm PR #2857)!

Phase 6B proved a fundamental architectural law for raw-3D Herculaneum ink detection:
  - 3D ViTs (`DINOVOL-9.6um`) peak on their native 128^3 (1.23 mm) grid (0.8205 AP / 0.8457 AUC).
  - Pure 3D CNNs (`Plinius-HiRes-fs2` & `P3B_cal`) gain massively from expanded 3D context:
      * 128^3 -> 160^3: HiRes jumped 0.7631 -> 0.8055 AP (+0.0424), P3B zero-shot jumped 0.7461 -> 0.7699 AP (+0.0238 / +0.0451 AUC)!
      * Asymmetric Multi-FOV `Asym-v4B-2` smashed ALL records: 0.8743 AP / 0.8967 AUC / 0.0000 FPR / 0.2109 FPR@80R / 7.20x bleed!

Phase 7 tests the physical PR #2857 ceiling (<= 2.50 mm) in ~5 minutes on L4-24GB:
  1. Expands the EXACT locked 48 val (`PHerc0814` + `PHerc0009B`) + 16 Z-disjoint `PHerc1667` val_bleed crops
     to BOTH `192^3` (1.843 mm <= 2.50 mm) AND `224^3` (2.150 mm <= 2.50 mm) with bit-for-bit `np.array_equal`
     verification of the 128^3 interior!
  2. Evaluates `Plinius-HiRes-fs2-v4-160-polish` and `P3B_cal` at `160^3`, `192^3`, and `224^3` (8x TTA)
     — testing whether pure 3D CNNs continue scaling toward 0.82+ AP / 0.84+ AUC right up to 2.15 mm!
  3. Sweeps Asymmetric Multi-FOV `Plinius-3D-v5` (`128^3` Champion ViTs + `160^3/192^3/224^3` CNNs)
     targeting >= 0.880 AP / >= 0.900 AUC / < 0.20 FPR@80R and emits an audited PR #2857 Certificate!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import FRONTIER_MODELS
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta, materialize_phase3_dataset
from herculaneum_v2.plinius_submit import (
    PliniusV3Manifest,
    PliniusV3MemberSpec,
    generate_prize_audit_certificate,
)
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta
from herculaneum_v2.stos_runner import load_stos_model_module

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore
from run_phase5b_plinius_v3_a100_colab import _eval_logits  # type: ignore
from run_phase6_context160_v4_colab import _expand_exact_samples_to_side, materialize_160_dataset  # type: ignore


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase7_multifov_192_224"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    stos_ckpt = ckpt_dir / FRONTIER_MODELS["stos"].filename
    dino_ckpt = ckpt_dir / FRONTIER_MODELS["dinovol_9p6um"].filename

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== PHASE 7: ASYMMETRIC MULTI-FOV 192^3 (1.84 mm) & 224^3 (2.15 mm <= 2.50 mm) PROBE | GPU={profile.tier} ===")

    # 1. Restore locked 128^3 and verified 160^3 val/val_bleed splits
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

    # 2. Materialize bit-exact 192^3 (1.843 mm) and 224^3 (2.150 mm) val + val_bleed splits (~25s total!)
    t_m = time.time()
    va_192 = _expand_exact_samples_to_side(splits_p3["val"], cache_dir / "crops_9um_192_val" / "val", target_side=192, max_workers=12)
    vb_192 = _expand_exact_samples_to_side(splits_p3["val_bleed"], cache_dir / "crops_9um_192_val" / "val_bleed", target_side=192, max_workers=12)
    va_224 = _expand_exact_samples_to_side(splits_p3["val"], cache_dir / "crops_9um_224_val" / "val", target_side=224, max_workers=12)
    vb_224 = _expand_exact_samples_to_side(splits_p3["val_bleed"], cache_dir / "crops_9um_224_val" / "val_bleed", target_side=224, max_workers=12)
    print(f"[phase7] Bit-exact verified 192^3 (1.84 mm) & 224^3 (2.15 mm) val/val_bleed in {time.time()-t_m:.1f}s!")

    sm = load_stos_model_module("/content/villa")
    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    p_v2d = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"
    p_h160_pol = drive_root / "track_b" / "phase6b_plinius_v4_polish" / "Plinius-HiRes-fs2-v4-160-polish" / "best.pt"

    mv: dict[str, np.ndarray] = {}
    mb: dict[str, np.ndarray] = {}
    singles: dict[str, Any] = {}

    # 3. Evaluate Pure 3D CNN #1 (Plinius-HiRes-fs2-v4-160-polish) across 160^3 -> 192^3 -> 224^3 (8x TTA!)
    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    m_h = PliniusV2Model(sb, skip_channels=24).to(device)
    m_h.load_state_dict(torch.load(p_h160_pol, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    m_h.eval()
    for tag, va, vb in [
        ("hires_160", splits_160["val"], splits_160["val_bleed"]),
        ("hires_192", va_192, vb_192),
        ("hires_224", va_224, vb_224),
    ]:
        vm, rv = evaluate_plinius_v2_with_tta(m_h, sm, va, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        bm, rb = evaluate_plinius_v2_with_tta(m_h, sm, vb, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        mv[tag], mb[tag] = rv["logits"], rb["logits"]
        singles[tag] = {"val": vm, "bleed": br}
        print(f"  [CNN Scaling {tag:10s}] 8x TTA | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
    ref_v, ref_b = rv, rb
    del m_h, sb
    torch.cuda.empty_cache()

    # 4. Evaluate Pure 3D CNN #2 (P3B_cal) across 160^3 -> 192^3 -> 224^3 (8x TTA!)
    ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    ms.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
    ms.eval()
    for tag, va, vb in [
        ("p3b_160", splits_160["val"], splits_160["val_bleed"]),
        ("p3b_192", va_192, vb_192),
        ("p3b_224", va_224, vb_224),
    ]:
        vm, rv = evaluate_stos_with_tta(ms, sm, va, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        bm, rb = evaluate_stos_with_tta(ms, sm, vb, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        mv[tag], mb[tag] = rv["logits"], rb["logits"]
        singles[tag] = {"val": vm, "bleed": br}
        print(f"  [CNN Scaling {tag:10s}] 8x TTA | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
    del ms
    torch.cuda.empty_cache()

    # 5. Evaluate our 3 Native-128^3 3D ViT Champions (8x TTA!)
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

    assert np.array_equal(ref_v["y"], rv["y"]), "Point alignment mismatch!"
    print("\n=== PHASE 7 ASYMMETRIC MULTI-FOV (128^3 ViTs + 160^3/192^3/224^3 CNNs) BENCHMARK ===")
    recipes = [
        ("Asym-v4B-2 Baseline (60% 128^3 ViTs + 30% HiRes-160 + 10% P3B-160)", {"dino_128_v3s1": 0.35, "dino_128_v2": 0.15, "dino_128_v3s3": 0.10, "hires_160": 0.30, "p3b_160": 0.10}, 160),
        ("Asym-v5-192 (60% 128^3 ViTs + 30% HiRes-192 + 10% P3B-192)", {"dino_128_v3s1": 0.35, "dino_128_v2": 0.15, "dino_128_v3s3": 0.10, "hires_192": 0.30, "p3b_192": 0.10}, 192),
        ("Asym-v5-224 (60% 128^3 ViTs + 30% HiRes-224 + 10% P3B-224)", {"dino_128_v3s1": 0.35, "dino_128_v2": 0.15, "dino_128_v3s3": 0.10, "hires_224": 0.30, "p3b_224": 0.10}, 224),
        ("Asym-v5-MultiScale-A (55% 128^3 ViTs + 15% HiRes-160 + 20% HiRes-192 + 10% P3B-192)", {"dino_128_v3s1": 0.32, "dino_128_v2": 0.13, "dino_128_v3s3": 0.10, "hires_160": 0.15, "hires_192": 0.20, "p3b_192": 0.10}, 192),
        ("Asym-v5-MultiScale-B (55% 128^3 ViTs + 15% HiRes-160 + 15% HiRes-224 + 15% P3B-224)", {"dino_128_v3s1": 0.32, "dino_128_v2": 0.13, "dino_128_v3s3": 0.10, "hires_160": 0.15, "hires_224": 0.15, "p3b_224": 0.15}, 224),
        ("Asym-v5-TriFOV (50% 128^3 ViTs + 15% HiRes-160 + 15% HiRes-192 + 10% HiRes-224 + 10% P3B-224)", {"dino_128_v3s1": 0.28, "dino_128_v2": 0.12, "dino_128_v3s3": 0.10, "hires_160": 0.15, "hires_192": 0.15, "hires_224": 0.10, "p3b_224": 0.10}, 224),
    ]
    best_lbl, best_sc, best_vm, best_bm, best_w, best_side = "", -1.0, {}, {}, {}, 160
    all_ens = {}
    for label, wts, max_side in recipes:
        lg_v = sum(w * mv[k] for k, w in wts.items())
        lg_b = sum(w * mb[k] for k, w in wts.items())
        vm = _eval_logits(lg_v, ref_v["y"], ref_v["cls"], ref_v["scroll"])
        bm = _eval_logits(lg_b, ref_b["y"], ref_b["cls"], ref_b["scroll"])
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        all_ens[label] = {"weights": wts, "max_side": max_side, "val": vm, "val_bleed": bm}
        print(f"  {label:95s} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
        sc = 0.50 * float(vm["equal_parent_ap"]) + 0.45 * float(vm["equal_parent_auc"]) + 0.05 * min(float(br or 0.0), 8.0) / 8.0
        if sc > best_sc:
            best_sc, best_lbl, best_vm, best_bm, best_w, best_side = sc, label, vm, bm, wts, max_side

    manifest = PliniusV3Manifest(
        version=f"Plinius-3D-v5-Asymmetric-MultiFOV-{best_side}",
        crop_side_voxels=best_side,
        max_voxel_spacing_um=9.6,
        use_8x_tta=True,
        members=[PliniusV3MemberSpec(k, "plinius_v5", str(out_dir), float(w)) for k, w in best_w.items()],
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
        out_path=out_dir / "PLINIUS_3D_V5_PRIZE_CERTIFICATE.json",
    )
    print(f"\n>>> PHASE 7 WINNER: {best_lbl}")
    print(f"    AP={best_vm['equal_parent_ap']:.4f} | AUC={best_vm['equal_parent_auc']:.4f} | FPR={best_vm['no_ink_fpr_at_05']:.4f} | FPR@80R={best_vm.get('fpr_at_80_recall')} | bleed={br_best}")
    print(f"    PR #2857 Crop: {cert['pr2857_crop_compliance']['physical_crop_mm']} mm <= 2.5 mm ({cert['pr2857_crop_compliance']['status']}) | elapsed={time.time()-t0:.1f}s")

    (out_dir / "PHASE7_MULTIFOV_SUMMARY.json").write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "cnn_scaling": singles, "best_label": best_lbl, "ensemble_results": all_ens}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
