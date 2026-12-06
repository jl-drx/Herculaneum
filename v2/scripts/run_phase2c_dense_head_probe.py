"""Phase 2C Fast Scientific Probe (30s on L4): DINOVOL-8um PointDenseHead (ink + dense FPN).

Tests the pretrained 640k-step PointDenseHead (fpn + stride-1/2/4 CNN skips + ink_proj[32] + obj_proj[64])
directly on our cached 9.6 um cross-scroll benchmark (train: 4 scrolls, unseen val: PHerc0814 & PHerc0009B):
1. Compares zscore vs [0,1] normalization.
2. Evaluates linear & 2-layer MLP probes on:
   - `ink` (32-d semantic ink subspace)
   - `dense` (64-d sheet/fiber instance subspace)
   - `ink + dense` (96-d combined full-res FPN point feature)
   - `tokens` (480-d stride-8 ViT tokens for direct apples-to-apples comparison)
3. Tests immediate late fusion with our Phase 2B best `stos` checkpoint on unseen scrolls!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from herculaneum_v2.dinovol_loader import extract_dinovol_point_features, load_dinovol_backbone
from herculaneum_v2.metrics import blank_papyrus_fpr, equal_parent_summary, evaluate_region
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import materialize_9um_crop_cache


def extract_split_features(dinovol, samples, device, amp_dtype, norm_mode="none", max_pts_per_crop=512):
    ink_all, dense_all, tok_all, trunk_all, y_all, cls_all, sc_all = [], [], [], [], [], [], []
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8 = d["ct_u8"]
            pts_np = d["pts_zyx"]
            cls_np = d["cls_id"]
            if pts_np.shape[0] == 0:
                continue
            if max_pts_per_crop and pts_np.shape[0] > max_pts_per_crop:
                rng = np.random.default_rng(42)
                idx = rng.choice(pts_np.shape[0], size=max_pts_per_crop, replace=False)
                pts_np = pts_np[idx]
                cls_np = cls_np[idx]

            ct_t = torch.from_numpy(ct_u8.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            pts_t = torch.from_numpy(pts_np).to(device)
            res = extract_dinovol_point_features(dinovol, ct_t, [pts_t], amp_dtype=amp_dtype, norm_mode=norm_mode)
            ink_all.append(res["ink"].float().cpu().numpy())
            dense_all.append(res["dense"].float().cpu().numpy())
            tok_all.append(res["tokens"].float().cpu().numpy())
            trunk_all.append(res["trunk"].float().cpu().numpy())
            y_all.append((cls_np == 1).astype(np.int32))
            cls_all.append(cls_np.astype(np.int16))
            sc_all.extend([s.scroll] * len(cls_np))

    return {
        "ink": np.concatenate(ink_all, axis=0),
        "dense": np.concatenate(dense_all, axis=0),
        "tokens": np.concatenate(tok_all, axis=0),
        "trunk": np.concatenate(trunk_all, axis=0),
        "y": np.concatenate(y_all, axis=0),
        "cls": np.concatenate(cls_all, axis=0),
        "scroll": np.asarray(sc_all),
    }


def fit_and_eval_probe(X_tr, y_tr, X_va, y_va, cls_va, sc_va, *, hidden=0, steps=400, lr=1e-2, wd=1e-3, device="cuda"):
    torch.manual_seed(42)
    Xtr = torch.from_numpy(X_tr).float().to(device)
    ytr = torch.from_numpy(y_tr).float().to(device)
    Xva = torch.from_numpy(X_va).float().to(device)

    in_dim = X_tr.shape[1]
    if hidden > 0:
        model = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        ).to(device)
    else:
        model = nn.Linear(in_dim, 1).to(device)

    n_pos = ytr.sum().clamp(min=1.0)
    n_neg = (1.0 - ytr).sum().clamp(min=1.0)
    pos_weight = (n_neg / n_pos).clamp(max=4.0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        model.train()
        logits = model(Xtr).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, ytr, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(Xva).squeeze(-1)).cpu().numpy()

    regions = []
    for sc in sorted(set(sc_va.tolist())):
        m = sc_va == sc
        regions.append(evaluate_region(sc, f"{sc}_9um", probs[m].tolist(), y_va[m].tolist()))
    summary = equal_parent_summary(regions)
    no_ink_m = cls_va == 0
    summary["no_ink_fpr_at_05"] = blank_papyrus_fpr(probs[no_ink_m].tolist(), threshold=0.5) if np.any(no_ink_m) else None
    return summary, probs


def eval_stos_probs(ckpt_path: Path, samples, device, amp_dtype):
    sm = load_stos_model_module("/content/villa")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stos_model, _ = sm.load_checkpoint("/content/cache/checkpoints/stos-25.57m-linear-fs4.pt", weights="teacher", device=device)
    stos_model.load_state_dict(ck["stos_state"], strict=True)
    stos_model.eval()
    probs_all, y_all, cls_all, sc_all = [], [], [], []
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8 = d["ct_u8"]
            pts_t = torch.from_numpy(d["pts_zyx"]).to(device)
            cls_np = d["cls_id"]
            if pts_t.shape[0] == 0:
                continue
            ct_t = torch.from_numpy(ct_u8.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            val_t = torch.from_numpy(ct_u8 > 0).unsqueeze(0).to(device)
            sp_t = torch.tensor([s.spacing_um], dtype=torch.float32, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                field = stos_model(ct_t, val_t, sp_t)
                qf = sm.sample_field(field[0], pts_t, stos_model.config.field_stride)
                logits = sm.ink_logits(stos_model.ink, qf)
            probs_all.append(torch.sigmoid(logits).float().cpu().numpy())
            y_all.append((cls_np == 1).astype(np.int32))
            cls_all.append(cls_np.astype(np.int16))
            sc_all.extend([s.scroll] * len(cls_np))
    return np.concatenate(probs_all), np.concatenate(y_all), np.concatenate(cls_all), np.asarray(sc_all)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16
    cache_dir = Path("/content/cache")
    out_dir = Path("/content/drive/MyDrive/Herculaneum/v2/track_b/phase2c_dense_head")
    out_dir.mkdir(parents=True, exist_ok=True)

    crops_dir = cache_dir / "crops_9um"
    drive_tar = Path("/content/drive/MyDrive/Herculaneum/v2/cache/crops_9um_s42.tar")
    drive_tar.parent.mkdir(parents=True, exist_ok=True)
    if not (crops_dir / "index_s42_tr24_va16.json").exists() and drive_tar.exists():
        print(f"Restoring cached crops from {drive_tar} ...")
        crops_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(drive_tar, "r") as tf:
            tf.extractall(crops_dir)

    splits = materialize_9um_crop_cache(
        parquet_path=cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet",
        cache_dir=crops_dir,
        crops_per_train_scroll=24,
        crops_per_val_scroll=16,
        crop_side=128,
        seed=42,
    )
    if not drive_tar.exists():
        print(f"Saving single-file crop archive to {drive_tar} for 2-second future restarts...")
        tmp_tar = drive_tar.with_suffix(".tar.tmp")
        with tarfile.open(tmp_tar, "w") as tf:
            for p in sorted(crops_dir.iterdir()):
                tf.add(p, arcname=p.name)
        tmp_tar.replace(drive_tar)

    dinovol = load_dinovol_backbone(
        cache_dir / "checkpoints" / "teacher_step_640000.pt",
        device=device,
        villa_root="/content/villa",
        freeze=True,
        load_dense_head=True,
    )
    print(f"Loaded DINOVOL + PointDenseHead | embed_dim={dinovol.embed_dim} | ink_dim={dinovol.ink_dim} | obj_dim={dinovol.obj_dim} | trunk_dim={dinovol.trunk_dim}")

    results = {}
    best_dino_probs = None
    best_dino_ap = -1.0
    best_dino_tag = ""

    for norm_mode in ("none", "u8", "zscore_nonzero"):
        t1 = time.time()
        tr = extract_split_features(dinovol, splits["train"], device, amp_dtype, norm_mode=norm_mode, max_pts_per_crop=512)
        va = extract_split_features(dinovol, splits["val"], device, amp_dtype, norm_mode=norm_mode, max_pts_per_crop=0)
        print(f"\n--- norm_mode={norm_mode} extracted in {time.time()-t1:.1f}s (train_pts={len(tr['y'])}, val_pts={len(va['y'])}) ---")

        feature_sets = {
            "trunk_384d": (tr["trunk"], va["trunk"]),
            "tokens_480d": (tr["tokens"], va["tokens"]),
            "trunk_plus_tok_864d": (
                np.concatenate([tr["trunk"], tr["tokens"]], axis=1),
                np.concatenate([va["trunk"], va["tokens"]], axis=1),
            ),
            "all_960d": (
                np.concatenate([tr["ink"], tr["dense"], tr["trunk"], tr["tokens"]], axis=1),
                np.concatenate([va["ink"], va["dense"], va["trunk"], va["tokens"]], axis=1),
            ),
        }

        for fname, (Xtr, Xva) in feature_sets.items():
            for head_name, hidden in (("linear", 0), ("mlp128", 128)):
                tag = f"{norm_mode}_{fname}_{head_name}"
                summ, probs = fit_and_eval_probe(Xtr, tr["y"], Xva, va["y"], va["cls"], va["scroll"], hidden=hidden, device=device)
                ap = float(summ["equal_parent_ap"] or 0.0)
                auc = float(summ["equal_parent_auc"] or 0.0)
                fpr = summ["no_ink_fpr_at_05"]
                results[tag] = {"ap": ap, "auc": auc, "no_ink_fpr": fpr}
                print(f"  {tag:36s} | AP={ap:.4f} | AUC={auc:.4f} | no_ink_FPR={fpr:.4f}")
                if ap > best_dino_ap:
                    best_dino_ap = ap
                    best_dino_probs = probs
                    best_dino_tag = tag

    # Late fusion test with our best B1 / B1v2 stos checkpoints!
    print("\n=== LATE FUSION CHECK: BEST STOS + BEST DINOVOL PointDenseHead ===")
    for ck_label, ck_path in [
        ("B1_best", Path("/content/drive/MyDrive/Herculaneum/v2/track_b/phase2_pilot/B1_stos_finetune_9um/best.pt")),
        ("B1v2_best", Path("/content/drive/MyDrive/Herculaneum/v2/track_b/phase2b_v2/B1v2_stos_reg_ema_9um/best.pt")),
    ]:
        if not ck_path.exists():
            print(f"  [missing] {ck_path}")
            continue
        p_stos, y_va, cls_va, sc_va = eval_stos_probs(ck_path, splits["val"], device, amp_dtype)
        for alpha in (1.0, 0.85, 0.70, 0.50, 0.30, 0.0):
            p_blend = alpha * p_stos + (1.0 - alpha) * best_dino_probs
            regs = [
                evaluate_region(sc, f"{sc}_9um", p_blend[sc_va == sc].tolist(), y_va[sc_va == sc].tolist())
                for sc in sorted(set(sc_va.tolist()))
            ]
            s = equal_parent_summary(regs)
            fpr = blank_papyrus_fpr(p_blend[cls_va == 0].tolist(), threshold=0.5)
            key = f"blend_{ck_label}_a{int(alpha*100)}"
            results[key] = {"ap": s["equal_parent_ap"], "auc": s["equal_parent_auc"], "no_ink_fpr": fpr}
            print(f"  {ck_label} (alpha={alpha:.2f} stos + {1-alpha:.2f} {best_dino_tag}) | AP={s['equal_parent_ap']:.4f} | AUC={s['equal_parent_auc']:.4f} | no_ink_FPR={fpr:.4f}")

    out_path = out_dir / "PHASE2C_DENSE_HEAD_RESULTS.json"
    out_path.write_text(json.dumps({"best_dino_tag": best_dino_tag, "results": results}, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s | Saved: {out_path}")


if __name__ == "__main__":
    main()
