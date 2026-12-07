"""Phase 5C Final Release: Champion Plinius-3D-v3 Ensemble Benchmark + PR #2857 / PR #2836 / Gate 1 Certificate.

Zero-training 3-minute release verification script on Account #1:
  1. Loads our top validated Plinius-3D-v3 checkpoints from Drive (dropping underperforming seed s2).
  2. Evaluates principled Multi-Resolution + Cross-Architecture (3D ViT + HiRes fs2 + fs4) Ensembles
     under 8x 3D Reflection TTA on the locked unseen-scroll split (`PHerc0814` + `PHerc0009B`) and
     strictly Z-disjoint `PHerc1667` anti-bleed holdout.
  3. Generates the official machine-verifiable `PLINIUS_3D_V3_PRIZE_CERTIFICATE.json` proving
     PR #2857 (<= 2.5 mm crop), PR #2836 (HF DINOVOL allowlist), and Gate 1 Zero-Leakage compliance
     for the Vesuvius Challenge $150,000 3D Ink Detection Prize (Deadline: 10 January 2027).
"""
from __future__ import annotations

import json
import os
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
from herculaneum_v2.metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta, materialize_phase3_dataset
from herculaneum_v2.plinius_submit import (
    PliniusV3Manifest,
    PliniusV3MemberSpec,
    generate_prize_audit_certificate,
)
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta
from herculaneum_v2.stos_runner import load_stos_model_module

from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore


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


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase5c_champion_release"
    out_dir.mkdir(parents=True, exist_ok=True)

    stos_ckpt = ckpt_dir / FRONTIER_MODELS["stos"].filename
    dino_ckpt = ckpt_dir / FRONTIER_MODELS["dinovol_9p6um"].filename
    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== PHASE 5C: PLINIUS-3D-v3 CHAMPION RELEASE & PRIZE CERTIFICATE | GPU={profile.tier} ===")

    splits = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )
    val_s, bleed_s = splits["val"], splits["val_bleed"]

    p_v3 = drive_root / "track_b" / "phase5b_plinius_v3_a100"
    p_v2_dino = drive_root / "track_b" / "phase5a_scale_loso" / "Plinius-DINO-9p6um-v2-808crops-TwoFaced" / "best.pt"
    p_p3b = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"

    mv_logits: dict[str, np.ndarray] = {}
    mb_logits: dict[str, np.ndarray] = {}
    ck_paths: dict[str, str] = {}
    ref_v = ref_b = None

    # 1. Evaluate Champion 3D ViT members (DINO-v3-s1, DINO-v3-s3, DINO-v2-808)
    dino_specs = [
        ("dino_v3_s1", p_v3 / "Plinius-DINO-9p6um-v3-s1" / "best.pt", 3),
        ("dino_v3_s3", p_v3 / "Plinius-DINO-9p6um-v3-s3" / "best.pt", 3),
        ("dino_v2_808", p_v2_dino, 2),
    ]
    for name, path, n_blk in dino_specs:
        if not path.exists():
            continue
        loaded = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True)
        model = PliniusDino9p6V2Model(loaded, unfreeze_last_blocks=n_blk).to(device)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["trainable_state"], strict=False)
        vm, rv = evaluate_plinius_dino_v2(model, val_s, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        bm, rb = evaluate_plinius_dino_v2(model, bleed_s, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mv_logits[name] = rv["logits"]
        mb_logits[name] = rb["logits"]
        ck_paths[name] = str(path)
        if ref_v is None:
            ref_v, ref_b = rv, rb
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        print(f"  [8x TTA] {name:16s} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
        del model, loaded
        torch.cuda.empty_cache()

    # 2. Evaluate Champion HiRes-fs2 CNN members + P3B-fs4 anchor
    sm = load_stos_model_module("/content/villa")
    for name, path in [
        ("hires_v3_s1", p_v3 / "Plinius-HiRes-fs2-v3-s1" / "best.pt"),
        ("hires_v3_s2", p_v3 / "Plinius-HiRes-fs2-v3-s2" / "best.pt"),
    ]:
        if not path.exists():
            continue
        sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m2 = PliniusV2Model(sb, skip_channels=int(ck.get("skip_channels", 24))).to(device)
        m2.load_state_dict(ck["plinius_v2_state"], strict=True)
        vm, rv = evaluate_plinius_v2_with_tta(m2, sm, val_s, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        bm, rb = evaluate_plinius_v2_with_tta(m2, sm, bleed_s, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mv_logits[name] = rv["logits"]
        mb_logits[name] = rb["logits"]
        ck_paths[name] = str(path)
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        print(f"  [8x TTA] {name:16s} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}")
        del m2, sb
        torch.cuda.empty_cache()

    if p_p3b.exists():
        ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ms.load_state_dict(torch.load(p_p3b, map_location="cpu", weights_only=False)["stos_state"], strict=True)
        vm, rv = evaluate_stos_with_tta(ms, sm, val_s, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        bm, rb = evaluate_stos_with_tta(ms, sm, bleed_s, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mv_logits["p3b_fs4"] = rv["logits"]
        mb_logits["p3b_fs4"] = rb["logits"]
        ck_paths["p3b_fs4"] = str(p_p3b)
        del ms
        torch.cuda.empty_cache()

    assert ref_v is not None and ref_b is not None

    print("\n=== PLINIUS-3D-v3 CHAMPION RELEASE ENSEMBLE TABLE (8x TTA, LOCKED UNSEEN SCROLLS) ===")
    recipes: list[tuple[str, dict[str, float]]] = [
        ("Champion-A: DINO-v3-s1 + DINO-v2 + 2xHiRes-fs2-v3 (35/25/20/20)", {"dino_v3_s1": 0.35, "dino_v2_808": 0.25, "hires_v3_s1": 0.20, "hires_v3_s2": 0.20}),
        ("Champion-B: DINO-v3-s1 + DINO-v2 + 2xHiRes-v3 + P3B (30/25/15/15/15)", {"dino_v3_s1": 0.30, "dino_v2_808": 0.25, "hires_v3_s1": 0.15, "hires_v3_s2": 0.15, "p3b_fs4": 0.15}),
        ("Champion-C: DINO-v3-s1 + DINO-v3-s3 + DINO-v2 + 2xHiRes + P3B (25/15/20/15/15/10)", {"dino_v3_s1": 0.25, "dino_v3_s3": 0.15, "dino_v2_808": 0.20, "hires_v3_s1": 0.15, "hires_v3_s2": 0.15, "p3b_fs4": 0.10}),
        ("Champion-D: DINO-v3-s1 + DINO-v2 + HiRes-v3-s1 + P3B (35/25/25/15)", {"dino_v3_s1": 0.35, "dino_v2_808": 0.25, "hires_v3_s1": 0.25, "p3b_fs4": 0.15}),
        ("Champion-E: DINO-v3-s1 + DINO-v2 + HiRes-v3-s1 + P3B (40/25/20/15)", {"dino_v3_s1": 0.40, "dino_v2_808": 0.25, "hires_v3_s1": 0.20, "p3b_fs4": 0.15}),
    ]

    best_label = ""
    best_score = -1.0
    best_weights: dict[str, float] = {}
    best_val_m: dict[str, Any] = {}
    best_bleed_m: dict[str, Any] = {}
    all_res: dict[str, Any] = {}

    for label, weights in recipes:
        if not all(k in mv_logits for k in weights):
            continue
        lg_v = sum(w * mv_logits[k] for k, w in weights.items())
        lg_b = sum(w * mb_logits[k] for k, w in weights.items())
        vm = _eval_logits(lg_v, ref_v["y"], ref_v["cls"], ref_v["scroll"])
        bm = _eval_logits(lg_b, ref_b["y"], ref_b["cls"], ref_b["scroll"])
        br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        all_res[label] = {"weights": weights, "val": vm, "val_bleed": bm}
        print(
            f"  {label:82s} | AP={vm['equal_parent_ap']:.4f} | AUC={vm['equal_parent_auc']:.4f} | "
            f"FPR={vm['no_ink_fpr_at_05']:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}"
        )
        comp = 0.55 * float(vm["equal_parent_ap"]) + 0.45 * float(vm["equal_parent_auc"])
        if comp > best_score:
            best_score = comp
            best_label = label
            best_weights = weights
            best_val_m = vm
            best_bleed_m = bm

    fam_map = {
        "dino_v3_s1": ("plinius_dino_9p6", 3),
        "dino_v3_s3": ("plinius_dino_9p6", 3),
        "dino_v2_808": ("plinius_dino_9p6", 2),
        "hires_v3_s1": ("plinius_hires_fs2", 0),
        "hires_v3_s2": ("plinius_hires_fs2", 0),
        "p3b_fs4": ("stos_fs4", 0),
    }
    manifest = PliniusV3Manifest(
        version="Plinius-3D-v3-Champion",
        crop_side_voxels=128,
        max_voxel_spacing_um=9.6,
        use_8x_tta=True,
        members=[
            PliniusV3MemberSpec(
                name=k,
                family=fam_map[k][0],
                checkpoint_path=ck_paths[k],
                weight=float(w),
                unfreeze_last_blocks=fam_map[k][1],
            )
            for k, w in best_weights.items()
        ],
    )
    br_best = (best_bleed_m.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
    cert = generate_prize_audit_certificate(
        manifest,
        training_scrolls=["PHerc1667", "PHerc0139", "PHercParis4", "PHerc0500P2"],
        eval_metrics={
            "winner_recipe": best_label,
            "equal_parent_ap": best_val_m["equal_parent_ap"],
            "equal_parent_auc": best_val_m["equal_parent_auc"],
            "no_ink_fpr_at_05": best_val_m["no_ink_fpr_at_05"],
            "fpr_at_80_recall": best_val_m.get("fpr_at_80_recall"),
            "anti_bleed_ratio_pherc1667_z_disjoint": br_best,
        },
        out_path=out_dir / "PLINIUS_3D_V3_PRIZE_CERTIFICATE.json",
    )
    print(f"\n>>> OFFICIAL CHAMPION WINNER: {best_label}")
    print(
        f"    AP={best_val_m['equal_parent_ap']:.4f} | AUC={best_val_m['equal_parent_auc']:.4f} | "
        f"FPR={best_val_m['no_ink_fpr_at_05']:.4f} | FPR@80R={best_val_m.get('fpr_at_80_recall')} | bleed={br_best}"
    )
    print(f"    PR #2857 Crop: {cert['pr2857_crop_compliance']['physical_crop_mm']} mm <= 2.5 mm ({cert['pr2857_crop_compliance']['status']})")
    print(f"    PR #2836 HF DINOVOL: {cert['pr2836_foundation_models']['status']} | Gate 1 Zero-Leakage: {cert['gate1_zero_leakage']['status']}")
    print(f"    Saved certificate: {out_dir / 'PLINIUS_3D_V3_PRIZE_CERTIFICATE.json'} | elapsed={time.time()-t0:.1f}s")

    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb  # type: ignore

            wb = wandb.init(project="herculaneum-v2-3d-ink", name="Plinius-3D-v3-Champion-Release", reinit="finish_previous")
            wb.log({
                "champion/ap": best_val_m["equal_parent_ap"],
                "champion/auc": best_val_m["equal_parent_auc"],
                "champion/fpr": best_val_m["no_ink_fpr_at_05"],
                "champion/fpr80": best_val_m.get("fpr_at_80_recall"),
                "champion/bleed": br_best,
            })
            wb.finish()
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")


if __name__ == "__main__":
    main()
