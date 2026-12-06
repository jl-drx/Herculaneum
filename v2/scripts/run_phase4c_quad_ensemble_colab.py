"""Phase 4C Entrypoint: Quad-Ensemble Benchmark + Plinius-v2 step_1200 + DINOVOL-8um/9.6um PointDenseHead.

Zero-retraining diagnostic run (~8-10 min on L4-24GB) before scaling Plinius-3D-v3 on A100:
1. Evaluates all saved Plinius / stos checkpoints under 8x 3D Reflection TTA on the hard
   spatially stratified unseen-scroll split (PHerc0814 + PHerc0009B) & Z-disjoint PHerc1667 bleed split:
   - `plinius_v2_s200`  (`Plinius-3D-v2-HiRes-fs2/best.pt`, stride=2)
   - `plinius_v2_s1200` (`Plinius-3D-v2-HiRes-fs2/step_0001200.pt`, stride=2, 7.92x bleed!)
   - `plinius_v1`       (`Plinius-3D-v1/best.pt`, stride=4, two-faced)
   - `p3b_cal`          (`P3B_cal_stos_256crops_ema_antibleed/best.pt`, stride=4)
2. Benchmarks frozen `DINOVOL-8um` (`teacher_step_640000.pt`) PointDenseHead (raw [0,1] CT, 2x TTA)
   AND downloads/benchmarks `DINOVOL-9.6um` (`scrollprize/dinovol_ps8_9.6um_101626` -> `teacher_305k.pt`).
3. Sweeps multi-resolution + multi-architecture (stos + HiRes fs2 + DINOVOL) ensembles and saves
   the calibrated Quad Ensemble recipe + linear heads to Drive for both Track A & Track B v3.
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
from torch import nn
import torch.nn.functional as F

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.catalog import FRONTIER_MODELS
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinostos import anti_bleed_penalty
from herculaneum_v2.dinovol_loader import (
    LoadedDinovol,
    extract_dinovol_grid,
    extract_dinovol_point_features,
    load_dinovol_backbone,
)
from herculaneum_v2.metrics import (
    anti_bleed_ratio,
    blank_papyrus_fpr,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
)
from herculaneum_v2.phase3_pipeline import evaluate_stos_with_tta, materialize_phase3_dataset
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta, goldilocks_bce
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import CropSample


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


def _sample_grid_trilinear(grid_BCDHW: torch.Tensor, pts_zyx: torch.Tensor, side: int) -> torch.Tensor:
    """Sample [1, C, gd, gh, gw] feature grid at [P, 3] zyx voxel coordinates in [0, side-1]."""
    # grid_sample expects normalized coords in [-1, 1] ordered (x, y, z)
    norm_zyx = (pts_zyx.float() / max(1.0, float(side - 1))) * 2.0 - 1.0
    norm_xyz = norm_zyx[:, [2, 1, 0]].view(1, 1, 1, -1, 3)
    sampled = F.grid_sample(
        grid_BCDHW.float(),
        norm_xyz,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )  # [1, C, 1, 1, P]
    return sampled[0, :, 0, 0, :].transpose(0, 1).contiguous()


def _extract_dinovol_split(
    loaded: LoadedDinovol,
    samples: list[CropSample],
    *,
    device: torch.device,
    amp_dtype: Any,
    norm_mode: str = "none",
    max_pts: int = 0,
    use_2x_tta: bool = False,
    seed: int = 2027,
) -> dict[str, Any]:
    feats_l, y_l, cls_l, sc_l = [], [], [], []
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            if pts_np.shape[0] == 0:
                continue
            if max_pts and pts_np.shape[0] > max_pts:
                rng = np.random.default_rng(seed)
                idx = rng.choice(pts_np.shape[0], size=max_pts, replace=False)
                pts_np, cls_np = pts_np[idx], cls_np[idx]

            side = ct_u8.shape[0]
            ct_base = ct_u8.astype(np.float32) / 255.0
            views = []
            for do_zflip in ((False, True) if use_2x_tta else (False,)):
                ct_d = np.flip(ct_base, axis=0).copy() if do_zflip else ct_base
                pts_d = pts_np.copy()
                if do_zflip:
                    pts_d[:, 0] = (side - 1.0) - pts_d[:, 0]
                ct_t = torch.from_numpy(ct_d).unsqueeze(0).to(device)
                pts_t = torch.from_numpy(pts_d).to(device)
                if loaded.dense_head is not None:
                    res = extract_dinovol_point_features(
                        loaded, ct_t, [pts_t], amp_dtype=amp_dtype, norm_mode=norm_mode
                    )
                    parts = [res["ink"], res["dense"]]
                    if "trunk" in res:
                        parts.append(res["trunk"])
                    parts.append(res["tokens"])
                    vec = torch.cat(parts, dim=-1).float().cpu().numpy()
                else:
                    grid = extract_dinovol_grid(loaded, ct_t, amp_dtype=amp_dtype, norm_mode=norm_mode)
                    vec = _sample_grid_trilinear(grid, pts_t, side=side).float().cpu().numpy()
                views.append(vec)
            feats_l.append(np.mean(views, axis=0))
            y_l.append((cls_np == 1).astype(np.int32))
            cls_l.append(cls_np.astype(np.int16))
            sc_l.extend([s.scroll] * len(cls_np))

    return {
        "X": np.concatenate(feats_l, axis=0),
        "y": np.concatenate(y_l, axis=0),
        "cls": np.concatenate(cls_l, axis=0),
        "scroll": np.asarray(sc_l),
    }


def _train_linear_dinovol_head(
    tr: dict[str, Any],
    va: dict[str, Any],
    vb: dict[str, Any],
    *,
    device: torch.device,
    pos_weight: float = 0.70,
    neg_focal_gamma: float = 0.5,
    steps: int = 500,
    lr: float = 8e-3,
    weight_decay: float = 3e-2,
    seed: int = 2027,
) -> tuple[nn.Linear, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    Xtr = torch.from_numpy(tr["X"]).float().to(device)
    ytr = torch.from_numpy(tr["y"]).float().to(device)
    off_tr = torch.from_numpy(tr["cls"] >= 2).to(device)

    head = nn.Linear(Xtr.shape[1], 1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        head.train()
        lg = head(Xtr).squeeze(-1)
        loss = goldilocks_bce(lg, ytr, pos_weight=pos_weight, neg_focal_gamma=neg_focal_gamma) + 0.50 * anti_bleed_penalty(lg, off_tr, margin=-3.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        va_lg = head(torch.from_numpy(va["X"]).float().to(device)).squeeze(-1).cpu().numpy()
        vb_lg = head(torch.from_numpy(vb["X"]).float().to(device)).squeeze(-1).cpu().numpy()
    return head, va_lg, vb_lg


def _ensure_hf_checkpoint(pin_key: str, ckpt_dir: Path) -> Path | None:
    pin = FRONTIER_MODELS[pin_key]
    local_path = ckpt_dir / pin.filename
    if local_path.exists():
        return local_path
    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        print(f"[HF] Downloading {pin.repo_id}/{pin.filename} ...")
        dl = hf_hub_download(
            repo_id=pin.repo_id,
            filename=pin.filename,
            local_dir=str(ckpt_dir),
            token=os.environ.get("HF_TOKEN"),
        )
        return Path(dl)
    except Exception as exc:
        print(f"[HF] Failed to download {pin.repo_id}/{pin.filename}: {exc}")
        return None


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase4c_quad_ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    stos_ckpt = ckpt_dir / "stos-25.57m-linear-fs4.pt"

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== PHASE 4C: PLINIUS-3D QUAD-ENSEMBLE & DINOVOL-9.6um BENCHMARK | GPU={profile.tier} ===")

    splits = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )

    sm = load_stos_model_module("/content/villa")
    member_val: dict[str, np.ndarray] = {}
    member_bleed: dict[str, np.ndarray] = {}
    ref_val: dict[str, Any] | None = None
    ref_bleed: dict[str, Any] | None = None

    # 1. Evaluate Plinius-3D-v2 (fs2) checkpoints: best.pt (step 200) AND step_0001200.pt (7.92x bleed!)
    v2_dir = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2"
    for name, fname in [("plinius_v2_s200", "best.pt"), ("plinius_v2_s1200", "step_0001200.pt")]:
        p = v2_dir / fname
        if not p.exists():
            print(f"[skip] Missing {p}")
            continue
        stos_base, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = PliniusV2Model(stos_base, skip_channels=int(ck.get("skip_channels", 24))).to(device)
        model.load_state_dict(ck["plinius_v2_state"], strict=True)
        model.eval()
        mv, rv = evaluate_plinius_v2_with_tta(model, sm, splits["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mb, rb = evaluate_plinius_v2_with_tta(model, sm, splits["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val[name] = rv["logits"]
        member_bleed[name] = rb["logits"]
        if ref_val is None:
            ref_val, ref_bleed = rv, rb
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        print(
            f"  [8x TTA] {name:18s} (step={ck.get('step')}) | AP={mv['equal_parent_ap']:.4f} | "
            f"AUC={mv['equal_parent_auc']:.4f} | FPR={mv['no_ink_fpr_at_05']:.4f} | "
            f"FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )
        del model, stos_base
        torch.cuda.empty_cache()

    # 2. Evaluate stride=4 models: Plinius-3D-v1 & P3B_cal
    for name, p in [
        ("plinius_v1_fs4", drive_root / "track_b" / "phase4a_plinius_v1" / "Plinius-3D-v1" / "best.pt"),
        ("p3b_cal_fs4", drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"),
    ]:
        if not p.exists():
            print(f"[skip] Missing {p}")
            continue
        m_stos, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m_stos.load_state_dict(ck["stos_state"], strict=True)
        m_stos.eval()
        mv, rv = evaluate_stos_with_tta(m_stos, sm, splits["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        mb, rb = evaluate_stos_with_tta(m_stos, sm, splits["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val[name] = rv["logits"]
        member_bleed[name] = rb["logits"]
        if ref_val is None:
            ref_val, ref_bleed = rv, rb
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        print(
            f"  [8x TTA] {name:18s} (step={ck.get('step')}) | AP={mv['equal_parent_ap']:.4f} | "
            f"AUC={mv['equal_parent_auc']:.4f} | FPR={mv['no_ink_fpr_at_05']:.4f} | "
            f"FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )
        del m_stos
        torch.cuda.empty_cache()

    assert ref_val is not None and ref_bleed is not None

    # 3. Benchmark DINOVOL-8um (PointDenseHead) & DINOVOL-9.6um (teacher_305k.pt)
    dino_meta: dict[str, Any] = {}
    for dino_key in ("dinovol_8um", "dinovol_9p6um"):
        d_path = _ensure_hf_checkpoint(dino_key, ckpt_dir)
        if d_path is None or not d_path.exists():
            continue
        try:
            loaded = load_dinovol_backbone(
                d_path, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True
            )
            has_dh = loaded.dense_head is not None
            print(f"\n[{dino_key}] Loaded {d_path.name} | step={loaded.step} | embed_dim={loaded.embed_dim} | patch={loaded.patch_size} | dense_head={has_dh}")
            # Test raw [0,1] CT ("none"); if no dense_head also compare zscore to be thorough
            norm_modes = ("none",) if has_dh else ("none", "zscore")
            for nm in norm_modes:
                tr_d = _extract_dinovol_split(loaded, splits["train"], device=device, amp_dtype=amp_dtype, norm_mode=nm, max_pts=400, use_2x_tta=False)
                va_d = _extract_dinovol_split(loaded, splits["val"], device=device, amp_dtype=amp_dtype, norm_mode=nm, max_pts=0, use_2x_tta=True)
                vb_d = _extract_dinovol_split(loaded, splits["val_bleed"], device=device, amp_dtype=amp_dtype, norm_mode=nm, max_pts=0, use_2x_tta=True)
                head, va_lg, vb_lg = _train_linear_dinovol_head(tr_d, va_d, vb_d, device=device)
                mv = _eval_logits(va_lg, va_d["y"], va_d["cls"], va_d["scroll"])
                mb = _eval_logits(vb_lg, vb_d["y"], vb_d["cls"], vb_d["scroll"])
                br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                tag = f"{dino_key}_{nm}"
                member_val[tag] = va_lg
                member_bleed[tag] = vb_lg
                dino_meta[tag] = {
                    "has_dense_head": has_dh,
                    "feat_dim": int(tr_d["X"].shape[1]),
                    "norm_mode": nm,
                    "val": mv,
                    "val_bleed": mb,
                }
                torch.save(
                    {"head_state": head.state_dict(), "feat_dim": int(tr_d["X"].shape[1]), "norm_mode": nm, "dino_key": dino_key},
                    out_dir / f"{tag}_linear_head.pt",
                )
                print(
                    f"  [2x TTA] {tag:22s} (dim={tr_d['X'].shape[1]:4d}) | AP={mv['equal_parent_ap']:.4f} | "
                    f"AUC={mv['equal_parent_auc']:.4f} | FPR={mv['no_ink_fpr_at_05']:.4f} | "
                    f"FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
                )
            del loaded
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[{dino_key}] ERROR loading/probing {d_path}: {exc}")

    # 4. Sweep principled multi-resolution & multi-architecture ensembles
    print("\n=== PHASE 4C: PLINIUS-3D MULTI-FAMILY ENSEMBLE TABLE (UNSEEN SCROLLS, 8x TTA) ===")
    combos: list[tuple[str, dict[str, float]]] = [
        ("v2_s200 alone (fs2)", {"plinius_v2_s200": 1.0}),
        ("v2_s1200 alone (fs2, 7.9x bleed)", {"plinius_v2_s1200": 1.0}),
        ("v2_s200 + v2_s1200 (50/50 fs2)", {"plinius_v2_s200": 0.50, "plinius_v2_s1200": 0.50}),
        ("v2_s200 + P3B (50/50 baseline)", {"plinius_v2_s200": 0.50, "p3b_cal_fs4": 0.50}),
        ("v2_s1200 + P3B (50/50)", {"plinius_v2_s1200": 0.50, "p3b_cal_fs4": 0.50}),
        ("v2_s200 + v2_s1200 + P3B (30/30/40)", {"plinius_v2_s200": 0.30, "plinius_v2_s1200": 0.30, "p3b_cal_fs4": 0.40}),
        ("v2_s200 + v2_s1200 + v1 + P3B (25/25/20/30)", {"plinius_v2_s200": 0.25, "plinius_v2_s1200": 0.25, "plinius_v1_fs4": 0.20, "p3b_cal_fs4": 0.30}),
        ("Quad: v2_s200 + P3B + DINO8 (45/45/10)", {"plinius_v2_s200": 0.45, "p3b_cal_fs4": 0.45, "dinovol_8um_none": 0.10}),
        ("Quad: v2_s200 + P3B + DINO8 (40/40/20)", {"plinius_v2_s200": 0.40, "p3b_cal_fs4": 0.40, "dinovol_8um_none": 0.20}),
        ("Quad: v2_s1200 + P3B + DINO8 (45/45/10)", {"plinius_v2_s1200": 0.45, "p3b_cal_fs4": 0.45, "dinovol_8um_none": 0.10}),
        ("Quad: v2_s200+s1200 + P3B + DINO8 (25/25/35/15)", {"plinius_v2_s200": 0.25, "plinius_v2_s1200": 0.25, "p3b_cal_fs4": 0.35, "dinovol_8um_none": 0.15}),
        ("Quad: v2_s200 + P3B + DINO9.6 (45/45/10)", {"plinius_v2_s200": 0.45, "p3b_cal_fs4": 0.45, "dinovol_9p6um_none": 0.10}),
        ("Quad: v2_s200 + P3B + DINO9.6 (40/40/20)", {"plinius_v2_s200": 0.40, "p3b_cal_fs4": 0.40, "dinovol_9p6um_none": 0.20}),
        ("Penta: v2_s200+s1200 + P3B + DINO8 + DINO9.6 (25/20/35/10/10)", {"plinius_v2_s200": 0.25, "plinius_v2_s1200": 0.20, "p3b_cal_fs4": 0.35, "dinovol_8um_none": 0.10, "dinovol_9p6um_none": 0.10}),
    ]

    ens_results: dict[str, Any] = {}
    best_name, best_ap = "", -1.0
    for label, weights in combos:
        if not all(k in member_val for k in weights):
            continue
        lg_v = sum(w * member_val[k] for k, w in weights.items())
        lg_b = sum(w * member_bleed[k] for k, w in weights.items())
        mv = _eval_logits(lg_v, ref_val["y"], ref_val["cls"], ref_val["scroll"])
        mb = _eval_logits(lg_b, ref_bleed["y"], ref_bleed["cls"], ref_bleed["scroll"])
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        ens_results[label] = {"weights": weights, "val": mv, "val_bleed": mb}
        print(
            f"  {label:60s} | AP={mv['equal_parent_ap']:.4f} | AUC={mv['equal_parent_auc']:.4f} | "
            f"FPR={mv['no_ink_fpr_at_05']:.4f} | FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )
        if float(mv["equal_parent_ap"] or 0.0) > best_ap:
            best_ap = float(mv["equal_parent_ap"] or 0.0)
            best_name = label

    print(f"\n>>> BEST PHASE 4C ENSEMBLE: {best_name} | AP={best_ap:.4f} | elapsed={time.time()-t0:.1f}s")

    # Log headline to W&B if configured
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb  # type: ignore

            wb = wandb.init(project="herculaneum-v2-3d-ink", name="Plinius-3D-Phase4C-QuadEnsemble", reinit="finish_previous")
            bm = ens_results[best_name]["val"]
            bb = (ens_results[best_name]["val_bleed"].get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            wb.log({
                "best_ensemble_ap": bm["equal_parent_ap"],
                "best_ensemble_auc": bm["equal_parent_auc"],
                "best_ensemble_fpr": bm["no_ink_fpr_at_05"],
                "best_ensemble_fpr80": bm.get("fpr_at_80_recall"),
                "best_ensemble_bleed": bb,
            })
            wb.finish()
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "best_ensemble_name": best_name,
        "best_ensemble_ap": best_ap,
        "dinovol_probes": dino_meta,
        "ensemble_results": ens_results,
    }
    sp = out_dir / "QUAD_ENSEMBLE_SUMMARY.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {sp}")


if __name__ == "__main__":
    main()
