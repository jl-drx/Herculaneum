"""Phase 3 Scale-Up Entrypoint for Google Colab L4-24GB / A100.

Executes end-to-end:
1. Materializes spatially stratified Phase 3 dataset (256 train + 48 unseen-scroll val + 16 spatial-disjoint
   PHerc1667 anti-bleed val crops) and caches a single .tar archive to Drive for 5s future restarts.
2. Arm P3-A: Trains 1,000-step balanced-scroll EMA + 48-sym cube aug + active anti-bleed `stos`
   and evaluates both 1x and 8x 3D Flip TTA on unseen scrolls (PHerc0814, PHerc0009B) + anti-bleed split.
3. Arm P3-B (DinoStos-3D v3): Point-level fusion of P3-A 8x TTA `stos` + DINOVOL-8um `PointDenseHead`
   (raw [0,1] CT: ink_32 + dense_64 + trunk_384 + tokens_480 = 960-d) with calibrated logit blend.
4. Visual Before-vs-After MIP proof on fresh unsegmented scroll PHerc0483B (8.64 um, 116 keV).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.phase3_pipeline import (
    materialize_phase3_dataset,
    render_pherc0483b_before_after,
    train_phase3_point_fusion,
    train_phase3_stos,
)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase3b_calibrated"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    stos_ckpt = cache_dir / "checkpoints" / "stos-25.57m-linear-fs4.pt"
    dino_ckpt = cache_dir / "checkpoints" / "teacher_step_640000.pt"

    profile = select_gpu_profile()
    batch_size = min(4, max(2, profile.stos_batch_size))
    print(f"=== PHASE 3 SCALE-UP | GPU={profile.tier} | precision={profile.precision} | batch_size={batch_size} ===")

    # 1. Materialize / restore Phase 3 spatially stratified dataset
    splits = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        train_counts={"PHerc1667": 96, "PHerc0139": 72, "PHercParis4": 72, "PHerc0500P2": 16},
        val_counts={"PHerc0814": 24, "PHerc0009B": 24},
        bleed_val_crops=16,
        crop_side=128,
        seed=101,
        max_workers=8,
    )
    print(
        "Dataset ready:",
        {k: len(v) for k, v in splits.items()},
        "| val_bleed off-recto pts:",
        sum(x.n_off_recto for x in splits["val_bleed"]),
    )

    # 2. Arm P3-A v2: 1,000-step calibrated (pos_weight=1.0) + strong anti-bleed + crop-proportional EMA stos
    p3a = train_phase3_stos(
        arm_name="P3B_cal_stos_256crops_ema_antibleed",
        stos_ckpt=stos_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        val_bleed_samples=splits["val_bleed"],
        out_dir=out_dir,
        steps=1000,
        eval_every=200,
        batch_size=batch_size,
        lr=1.0e-4,
        weight_decay=1.0e-2,
        ema_decay=0.99,
        anti_bleed_weight=0.50,
        precision=profile.precision,
        seed=101,
    )

    # 3. Arm P3-B v2: Calibrated point-level DinoStos-3D v3 (P3-A v2 8x TTA stos + clean linear DINOVOL PointDenseHead 960d)
    p3b = train_phase3_point_fusion(
        arm_name="P3B_cal_dinostos_v3_point_fusion",
        stos_base_ckpt=stos_ckpt,
        p3a_best_ckpt=p3a["summary"]["best_ckpt_path"],
        dino_ckpt=dino_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        val_bleed_samples=splits["val_bleed"],
        out_dir=out_dir,
        precision=profile.precision,
        seed=101,
    )

    # 4. Visual Before-vs-After MIP proof on fresh scroll PHerc0483B (Nov 24 scan, 8.64 um)
    print("\n=== RENDERING BEFORE-VS-AFTER VISUAL PROOF ON PHerc0483B (8.64 um, 116 keV) ===")
    vis_stats = render_pherc0483b_before_after(
        stos_base_ckpt=stos_ckpt,
        p3a_best_ckpt=p3a["summary"]["best_ckpt_path"],
        out_png=out_dir / "PHerc0483B_B0_vs_Phase3B_Calibrated_MIP.png",
    )
    print("Visual comparison saved:", vis_stats)

    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "p3a_summary": p3a["summary"],
        "p3b_summary": p3b,
        "pherc0483b_visual": vis_stats,
    }
    summary_path = out_dir / "PHASE3_FINAL_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    s_b0 = p3a["summary"]["step0_val"]
    s_1x = p3a["summary"]["best_val_1x"]
    s_8x = p3a["summary"]["best_val_8x_tta"]
    best_k = f"alpha_{int(round(p3b['best_alpha_stos'] * 100))}"
    s_v3 = p3b["fusion_table"][best_k]["val"]
    print("\n================ PHASE 3 FINAL SCORECARD (UNSEEN SCROLLS: PHerc0814 & PHerc0009B) ================")
    print(f"B0  Official Frozen stos      | AP={s_b0['equal_parent_ap']:.4f} | AUC={s_b0['equal_parent_auc']:.4f} | no_ink_FPR={s_b0['no_ink_fpr_at_05']:.4f}")
    print(f"P3A Adapted stos (1x)         | AP={s_1x['equal_parent_ap']:.4f} | AUC={s_1x['equal_parent_auc']:.4f} | no_ink_FPR={s_1x['no_ink_fpr_at_05']:.4f} | FPR@80R={s_1x.get('fpr_at_80_recall')}")
    print(f"P3A Adapted stos (8x TTA)     | AP={s_8x['equal_parent_ap']:.4f} | AUC={s_8x['equal_parent_auc']:.4f} | no_ink_FPR={s_8x['no_ink_fpr_at_05']:.4f} | FPR@80R={s_8x.get('fpr_at_80_recall')}")
    print(f"P3B DinoStos-3D v3 (a={p3b['best_alpha_stos']:.2f})  | AP={s_v3['equal_parent_ap']:.4f} | AUC={s_v3['equal_parent_auc']:.4f} | no_ink_FPR={s_v3['no_ink_fpr_at_05']:.4f} | FPR@80R={s_v3.get('fpr_at_80_recall')}")
    print(f"Saved full scorecard: {summary_path}")


if __name__ == "__main__":
    main()
