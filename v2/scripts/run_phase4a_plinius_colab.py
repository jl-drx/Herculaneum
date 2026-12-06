"""Phase 4A Entrypoint: Plinius-3D v1 (Prior Calibration + Air-Void Mining + 296k Two-Faced Sheet Head).

Runs directly on our warm Google Colab L4-24GB session reusing `crops_9um_phase3_s101.tar`:
1. Syncs `hf://buckets/scrollprize/datasets/pherc1667-two-faced` (296,339 recto/verso/boundary/air scribbles).
2. Restores cached 320-crop Phase 3 dataset on NVMe (0s if already present, 5s from Drive .tar).
3. Trains `Plinius-3D-v1` (1,200 steps, focal-calibrated `pos_weight=0.35`, online air-void-rim
   hard-negative mining, 296k two-faced `SheetFaceAuxiliaryHead`, EMA=0.99, 48-sym cube aug).
4. Evaluates 1x & 8x 3D Reflection TTA + `Plinius-3D-v1-Fusion` (`DINOVOL-8um PointDenseHead` 2x TTA).
5. Renders side-by-side Before (`B0`) vs After (`Plinius-3D-v1`) MIP on fresh scroll `PHerc0483B` (8.64 um).
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.phase3_pipeline import materialize_phase3_dataset, render_pherc0483b_before_after
from herculaneum_v2.plinius import train_plinius_3d, train_plinius_dinovol_fusion


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase4a_plinius_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    two_faced_dir = cache_dir / "stos_datasets" / "pherc1667-two-faced"
    stos_ckpt = cache_dir / "checkpoints" / "stos-25.57m-linear-fs4.pt"
    dino_ckpt = cache_dir / "checkpoints" / "teacher_step_640000.pt"

    # 1. Sync 296,339 pherc1667-two-faced scribbles (~15 MB, 3s)
    if not list(two_faced_dir.rglob("*.parquet")):
        two_faced_dir.mkdir(parents=True, exist_ok=True)
        print("Syncing hf://buckets/scrollprize/datasets/pherc1667-two-faced ...")
        subprocess.run(
            ["hf", "buckets", "sync", "hf://buckets/scrollprize/datasets/pherc1667-two-faced", str(two_faced_dir)],
            check=True,
        )

    profile = select_gpu_profile()
    batch_size = min(4, max(2, profile.stos_batch_size))
    print(f"=== PHASE 4A: PLINIUS-3D v1 | GPU={profile.tier} | precision={profile.precision} | batch_size={batch_size} ===")

    # 2. Instant restore of cached 320-crop Phase 3 dataset
    splits = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )

    # 3. Train Plinius-3D-v1
    p4a = train_plinius_3d(
        model_name="Plinius-3D-v1",
        stos_ckpt=stos_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        val_bleed_samples=splits["val_bleed"],
        out_dir=out_dir,
        two_faced_dir=two_faced_dir,
        steps=1200,
        eval_every=200,
        batch_size=batch_size,
        lr=8.0e-5,
        weight_decay=1.5e-2,
        ema_decay=0.99,
        pos_weight=0.35,
        neg_focal_gamma=1.5,
        anti_bleed_weight=0.60,
        aux_sheet_weight=0.25,
        air_rim_samples=64,
        precision=profile.precision,
        seed=2027,
    )

    # 4. Calibrated Plinius-3D-v1 + DINOVOL-8um PointDenseHead Fusion
    p4f = train_plinius_dinovol_fusion(
        model_name="Plinius-3D-v1-Fusion",
        stos_base_ckpt=stos_ckpt,
        plinius_best_ckpt=p4a["best_ckpt_path"],
        dino_ckpt=dino_ckpt,
        train_samples=splits["train"],
        val_samples=splits["val"],
        val_bleed_samples=splits["val_bleed"],
        out_dir=out_dir,
        pos_weight=0.35,
        precision=profile.precision,
        seed=2027,
    )

    # 5. Visual Before (B0) vs After (Plinius-3D-v1) MIP proof on PHerc0483B (8.64 um, 116 keV)
    print("\n=== RENDERING VISUAL PROOF: B0 vs PLINIUS-3D-v1 ON PHerc0483B ===")
    vis_stats = render_pherc0483b_before_after(
        stos_base_ckpt=stos_ckpt,
        p3a_best_ckpt=p4a["best_ckpt_path"],
        out_png=out_dir / "PHerc0483B_B0_vs_Plinius3D_v1_MIP.png",
    )
    print("Visual proof saved:", vis_stats)

    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "plinius_v1": p4a,
        "plinius_v1_fusion": p4f,
        "pherc0483b_visual": vis_stats,
    }
    sp = out_dir / "PLINIUS_V1_FINAL_SUMMARY.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    s_b0 = p4a["step0_val"]
    s_1x = p4a["best_val_1x"]
    s_8x = p4a["best_val_8x_tta"]
    b_8x = (p4a["best_val_bleed_8x_tta"] or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio")
    bk = f"alpha_{int(round(p4f['best_alpha_plinius'] * 100))}"
    s_fu = p4f["fusion_table"][bk]["val"]
    b_fu = (p4f["fusion_table"][bk]["val_bleed"] or {}).get("anti_bleed", {}).get("recto_to_neighbor_ratio")
    print("\n================ PLINIUS-3D v1 FINAL SCORECARD (UNSEEN: PHerc0814 & PHerc0009B) ================")
    print(f"B0 Official Frozen stos        | AP={s_b0['equal_parent_ap']:.4f} | AUC={s_b0['equal_parent_auc']:.4f} | no_ink_FPR={s_b0['no_ink_fpr_at_05']:.4f}")
    print(f"Plinius-3D-v1 (1x)             | AP={s_1x['equal_parent_ap']:.4f} | AUC={s_1x['equal_parent_auc']:.4f} | no_ink_FPR={s_1x['no_ink_fpr_at_05']:.4f} | FPR@80R={s_1x.get('fpr_at_80_recall')}")
    print(f"Plinius-3D-v1 (8x TTA)         | AP={s_8x['equal_parent_ap']:.4f} | AUC={s_8x['equal_parent_auc']:.4f} | no_ink_FPR={s_8x['no_ink_fpr_at_05']:.4f} | FPR@80R={s_8x.get('fpr_at_80_recall')} | bleed={b_8x}")
    print(f"Plinius-3D-v1-Fusion (a={p4f['best_alpha_plinius']:.2f}) | AP={s_fu['equal_parent_ap']:.4f} | AUC={s_fu['equal_parent_auc']:.4f} | no_ink_FPR={s_fu['no_ink_fpr_at_05']:.4f} | FPR@80R={s_fu.get('fpr_at_80_recall')} | bleed={b_fu}")
    print(f"Saved: {sp}")


if __name__ == "__main__":
    main()
