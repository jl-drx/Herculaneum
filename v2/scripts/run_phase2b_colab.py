"""Phase 2B Controlled Experiment on Cached 9.6 um Cross-Scroll Benchmark.

Runs directly on a warm Colab L4/A100 runtime reusing /content/cache/crops_9um:
1. Diagnoses exact per-scroll label distribution in stos_ink_labels.parquet.
2. Arm D0: Standalone frozen DINOVOL-8um 3D probe (measures pure DINOVOL ink signal).
3. Arm B1v2: Regularized stos fine-tune (48-symmetry cube aug + lr=8e-5 + wd=1e-2 + EMA=0.985).
4. Arm B2v2: DinoStos-3D v2 (100-step adapter warmup + 10x adapter LR + per-channel gate + EMA).

Outputs COMPARISON_PHASE2B.json and atomic best checkpoints to Drive + W&B.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.train_dinostos import (
    inspect_label_distribution,
    materialize_9um_crop_cache,
    train_arm,
    train_dinovol_probe,
)


def main() -> None:
    cache_dir = Path("/content/cache")
    out_dir = Path("/content/drive/MyDrive/Herculaneum/v2/track_b/phase2b_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    stos_ckpt = cache_dir / "checkpoints" / "stos-25.57m-linear-fs4.pt"
    dino_ckpt = cache_dir / "checkpoints" / "teacher_step_640000.pt"

    profile = select_gpu_profile()
    batch_size = min(4, max(2, profile.stos_batch_size))
    print(f"Phase 2B | GPU={profile.tier} | precision={profile.precision} | batch_size={batch_size}")

    # 1. Exact per-scroll label distribution diagnostic
    label_dist = inspect_label_distribution(parquet_path)
    print("=== PER-SCROLL LABEL DISTRIBUTION (stos_ink_labels.parquet) ===")
    for sc, counts in sorted(label_dist.items()):
        print(f"  {sc:14s}: {counts}")

    # 2. Load already-materialized 128 crops from NVMe (instant!)
    splits = materialize_9um_crop_cache(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um",
        crops_per_train_scroll=24,
        crops_per_val_scroll=16,
        crop_side=128,
        seed=42,
    )
    print(f"Loaded cached crops: {len(splits['train'])} train, {len(splits['val'])} held-out val")
    print("Val off-recto counts:", {s.scroll: sum(x.n_off_recto for x in splits["val"] if x.scroll == s.scroll) for s in splits["val"]})
    print("Train off-recto counts:", {s.scroll: sum(x.n_off_recto for x in splits["train"] if x.scroll == s.scroll) for s in splits["train"]})

    # 3. Arm D0: Pure DINOVOL-8um 3D Probe (frozen teacher_step_640000.pt)
    res_d0 = train_dinovol_probe(
        arm_name="D0_pure_dinovol_8um_probe",
        dino_ckpt=dino_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        out_dir=out_dir,
        steps=200,
        eval_every=50,
        batch_size=batch_size,
        lr=1e-3,
        precision=profile.precision,
        seed=42,
    )

    # 4. Arm B1v2: Regularized EMA stos (48-symmetry cube aug + lr=8e-5 + EMA=0.985)
    res_b1v2 = train_arm(
        arm_name="B1v2_stos_reg_ema_9um",
        stos_ckpt=stos_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        out_dir=out_dir,
        use_dino_fusion=False,
        use_anti_bleed=True,
        steps=300,
        eval_every=75,
        batch_size=batch_size,
        lr=8e-5,
        weight_decay=1e-2,
        ema_decay=0.985,
        full_cube_symmetry=True,
        precision=profile.precision,
        seed=42,
    )

    # 5. Arm B2v2: DinoStos-3D v2 (100-step adapter warmup + 10x adapter LR + per-channel gate + EMA)
    res_b2v2 = train_arm(
        arm_name="B2v2_dinostos_3d_warmup_ema_9um",
        stos_ckpt=stos_ckpt,
        dino_ckpt=dino_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        out_dir=out_dir,
        use_dino_fusion=True,
        use_anti_bleed=True,
        steps=300,
        eval_every=75,
        batch_size=batch_size,
        lr=8e-5,
        adapter_lr_mult=12.0,
        adapter_warmup_steps=100,
        weight_decay=1e-2,
        ema_decay=0.985,
        init_gate=0.15,
        full_cube_symmetry=True,
        precision=profile.precision,
        seed=42,
    )

    comparison = {
        "label_distribution": label_dist,
        "D0_pure_dinovol_8um_probe": {
            "best_equal_parent_ap": res_d0["best_val_ap"],
            "final_val": res_d0["history"][-1]["val"],
            "elapsed_s": res_d0["elapsed_seconds"],
        },
        "B1v2_stos_reg_ema_9um": {
            "best_equal_parent_ap": res_b1v2["best_val_ap"],
            "final_val": res_b1v2["history"][-1]["val"],
            "elapsed_s": res_b1v2["elapsed_seconds"],
        },
        "B2v2_dinostos_3d_warmup_ema_9um": {
            "best_equal_parent_ap": res_b2v2["best_val_ap"],
            "final_val": res_b2v2["history"][-1]["val"],
            "elapsed_s": res_b2v2["elapsed_seconds"],
        },
    }
    comp_path = out_dir / "COMPARISON_PHASE2B.json"
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("\n=== PHASE 2B UNSEEN-SCROLL SUMMARY (PHerc0814 & PHerc0009B) ===")
    for name in ("D0_pure_dinovol_8um_probe", "B1v2_stos_reg_ema_9um", "B2v2_dinostos_3d_warmup_ema_9um"):
        info = comparison[name]
        m = info["final_val"]
        print(
            f"{name:32s} | best_AP={info['best_equal_parent_ap']:.4f} | "
            f"final_AP={m['equal_parent_ap']:.4f} | AUC={m['equal_parent_auc']:.4f} | "
            f"no_ink_FPR={m['no_ink_fpr_at_05']:.4f} | time={info['elapsed_s']}s"
        )
    print("Saved:", comp_path)


if __name__ == "__main__":
    main()
