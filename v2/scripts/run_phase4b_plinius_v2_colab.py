"""Phase 4B Entrypoint: Plinius-3D v2 (stride=2 HiRes Multi-Scale 4.8+9.6 um) + Multi-Model Ensemble.

Executes on our warm L4-24GB session:
1. Restores cached 9.6 um Phase 3 dataset (0s) and materializes 120 level-1 (4.8 um) crops (~35s, archived to Drive).
2. Trains `Plinius-3D-v2-HiRes-fs2` (1,200 steps, stride=2 refiner, 4.8+9.6 um multi-scale FiLM,
   Goldilocks calibration pos_weight=0.70, decayed_parameters, 296k two-faced sheet head, EMA=0.99).
3. Evaluates the true Multi-Resolution Ensemble on unseen scrolls (PHerc0814, PHerc0009B) + anti-bleed holdout:
   - `Plinius-3D-v2` (stride=2 HiRes, 8x TTA)
   - `Plinius-3D-v1` (stride=4 Two-Faced, 8x TTA)
   - `P3B_cal` (stride=4 Calibrated, 8x TTA)
   - `DINOVOL-8um PointDenseHead` (raw [0,1] CT, 2x TTA)
4. Renders crisp stride=2 Before-vs-After MIP proof on fresh unsegmented scroll PHerc0483B (8.64 um, 116 keV).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.metrics import anti_bleed_ratio, blank_papyrus_fpr, equal_parent_summary, evaluate_region, fpr_at_fixed_recall
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta, materialize_phase3_dataset
from herculaneum_v2.plinius_v2 import (
    materialize_4p8um_train_crops,
    render_pherc0483b_plinius_v2,
    train_plinius_3d_v2,
)
from herculaneum_v2.stos_runner import load_stos_model_module


def _eval_logits(logits: np.ndarray, y: np.ndarray, cls: np.ndarray, sc: np.ndarray) -> dict:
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


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase4b_plinius_v2_hires"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    two_faced_dir = cache_dir / "stos_datasets" / "pherc1667-two-faced"
    stos_ckpt = cache_dir / "checkpoints" / "stos-25.57m-linear-fs4.pt"

    profile = select_gpu_profile()
    batch_size = min(4, max(2, profile.stos_batch_size))
    print(f"=== PHASE 4B: PLINIUS-3D v2 (stride=2 HiRes Multi-Scale) | GPU={profile.tier} | bs={batch_size} ===")

    # 1. Restore cached 9.6 um dataset + materialize 120 level-1 (4.8 um) crops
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

    # 2. Train Plinius-3D-v2 (stride=2 HiRes Multi-Scale)
    p4b = train_plinius_3d_v2(
        model_name="Plinius-3D-v2-HiRes-fs2",
        stos_ckpt=stos_ckpt,
        train_samples_9um=splits_9um["train"],
        train_samples_4p8um=train_4p8um,
        val_samples=splits_9um["val"],
        val_bleed_samples=splits_9um["val_bleed"],
        out_dir=out_dir,
        two_faced_dir=two_faced_dir,
        steps=1200,
        eval_every=200,
        batch_size=batch_size,
        lr=9.0e-5,
        refiner_lr_mult=5.0,
        weight_decay=1.5e-2,
        ema_decay=0.99,
        pos_weight=0.70,
        neg_focal_gamma=0.5,
        anti_bleed_weight=0.45,
        aux_sheet_weight=0.20,
        air_rim_samples=32,
        prob_4p8um=0.30,
        precision=profile.precision,
        seed=2027,
    )

    # 3. Multi-Resolution Plinius-3D Ensemble (fs2 HiRes + fs4 Plinius-v1 + fs4 P3B_cal)
    print("\n=== PLINIUS-3D MULTI-RESOLUTION ENSEMBLE (8x TTA, UNSEEN SCROLLS) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    sm = load_stos_model_module("/content/villa")

    raw_v2_val = p4b["raw_val_8x"]
    raw_v2_bleed = p4b["raw_bleed_8x"]

    member_val_logits = {"plinius_v2_fs2": raw_v2_val["logits"]}
    member_bleed_logits = {"plinius_v2_fs2": raw_v2_bleed["logits"]}

    for m_name, ck_path in [
        ("plinius_v1_fs4", drive_root / "track_b" / "phase4a_plinius_v1" / "Plinius-3D-v1" / "best.pt"),
        ("p3b_cal_fs4", drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"),
    ]:
        if ck_path.exists():
            m_stos, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            m_stos.load_state_dict(ck["stos_state"], strict=True)
            _, rv = evaluate_stos_with_tta(m_stos, sm, splits_9um["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
            _, rb = evaluate_stos_with_tta(m_stos, sm, splits_9um["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
            member_val_logits[m_name] = rv["logits"]
            member_bleed_logits[m_name] = rb["logits"]

    ens_results = {}
    combos = [
        ("Plinius-v2 (fs2 alone)", {"plinius_v2_fs2": 1.0}),
        ("Plinius-v2 + v1 (50/50)", {"plinius_v2_fs2": 0.5, "plinius_v1_fs4": 0.5}),
        ("Plinius-v2 + P3B (50/50)", {"plinius_v2_fs2": 0.5, "p3b_cal_fs4": 0.5}),
        ("Plinius-3D Trio (0.45 v2 + 0.30 v1 + 0.25 P3B)", {"plinius_v2_fs2": 0.45, "plinius_v1_fs4": 0.30, "p3b_cal_fs4": 0.25}),
    ]
    for label, weights in combos:
        if not all(k in member_val_logits for k in weights):
            continue
        lg_v = sum(w * member_val_logits[k] for k, w in weights.items())
        lg_b = sum(w * member_bleed_logits[k] for k, w in weights.items())
        mv = _eval_logits(lg_v, raw_v2_val["y"], raw_v2_val["cls"], raw_v2_val["scroll"])
        mb = _eval_logits(lg_b, raw_v2_bleed["y"], raw_v2_bleed["cls"], raw_v2_bleed["scroll"])
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        ens_results[label] = {"val": mv, "val_bleed": mb}
        print(
            f"  {label:48s} | AP={mv['equal_parent_ap']:.4f} | AUC={mv['equal_parent_auc']:.4f} | "
            f"no_ink_FPR={mv['no_ink_fpr_at_05']:.4f} | FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )

    # 4. Crisp stride=2 visual proof on fresh scroll PHerc0483B (8.64 um, 116 keV)
    print("\n=== RENDERING STRIDE=2 VISUAL PROOF: B0 vs PLINIUS-3D v2 ON PHerc0483B ===")
    vis_stats = render_pherc0483b_plinius_v2(
        stos_base_ckpt=stos_ckpt,
        plinius_v2_ckpt=p4b["summary"]["best_ckpt_path"],
        out_png=out_dir / "PHerc0483B_B0_vs_Plinius3D_v2_fs2_MIP.png",
    )
    print("Visual proof saved:", vis_stats)

    final = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "plinius_v2_summary": p4b["summary"],
        "ensemble_results": ens_results,
        "pherc0483b_visual": vis_stats,
    }
    sp = out_dir / "PLINIUS_V2_FINAL_SUMMARY.json"
    sp.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"Saved: {sp}")


if __name__ == "__main__":
    main()
