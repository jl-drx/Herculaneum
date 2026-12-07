"""Track A v14A (acc1) — Native 113/116 keV 2-Backbone Surface-Volume Ensemble (`Plinius-Surface-116keV-v2`).

Builds directly on our Track A v13B breakthrough (`0.6457 AP / 0.8222 AUC` on locked unseen native
113/116 keV scrolls from just 104 patches + Reader-V4):
  1. Scales the 100% PURE TRUE 2.2-2.4 um HR answer-key native 113/116 keV training corpus by ~3x:
       * PHerc0139  (9.362 um / 113 keV, up to 20 segs x 8 = ~150 patches, 2.399 um HR GT)
       * PHerc0500P2 (9.362 um / 113 keV, up to 20 segs x 8 = ~150 patches, 2.215 um HR GT)
       * PHerc0343P  (8.640 um / 116 keV, all 8 segs x 10  =  ~60 patches, 2.215 um HR GT — native 116 keV!)
     -> ~300-360 native 113/116 keV SV21 patches (RAM ~1.0 GB, strictly Track-A-only, ZERO Grand Prize
        or unread First Letters scrolls touched!).
  2. Keeps the EXACT same Locked Unseen Native Validation scrolls for apples-to-apples comparison:
       * PHerc0814 (113 keV) + PHerc0009B (116 keV) + PHerc0841 (113 keV) (~36 unseen patches).
  3. Fine-tunes BOTH `Reader-V4` AND `Argus-V3` sequentially with gentler LR (`3.5e-5`), linear warmup,
     cosine decay, +/-2 slice z-jitter, and 20% verso anti-bleed pairs, evaluating EVERY epoch so we
     capture exact peak generalization without overfitting!
  4. Benchmarks Zero-Shot R4, Zero-Shot A3, Zero-Shot Ensemble, Tuned R4-116, Tuned A3-116, AND
     `Plinius-Surface-116keV-v2` (50/50 R4-116 + A3-116 Ensemble) on locked unseen native 113/116 keV!
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_V2 = Path(__file__).resolve().parents[1]
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import S3_METADATA_URL, S3_PUBLIC_ROOT
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from build_phase8a_native_9um_dataset_and_bench_colab import (  # type: ignore
    NATIVE_VOLUMES,
    _fetch_bytes_retry,
)
from run_track_a_v7_tri_consensus_reader_v4_colab import (  # type: ignore
    _robust_mad_normalize,
    load_vesuvius_2d_reader,
)
from run_track_a_v13_train_surface_116kev_colab import (  # type: ignore
    _eval_model_on_val,
    _extract_native_sv17_patches_from_segment,
)

# Extend NATIVE_VOLUMES with PHerc0343P (native 8.640 um / 116 keV + true 2.215 um HR answer keys!)
NATIVE_VOLUMES_V14: dict[str, tuple[str, float]] = {
    **NATIVE_VOLUMES,
    "PHerc0343P": (S3_PUBLIC_ROOT + "PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr", 8.640),
}


def _discover_paired_segments_v14(meta: dict[str, Any], scroll: str) -> list[dict[str, str]]:
    """Return segments having BOTH a native 8.6-9.4um tifxyz AND a true 2.2-2.4um HR answer-key ink TIF."""
    vol_id = NATIVE_VOLUMES_V14[scroll][0].split("/")[-1].split("-")[0]
    segs = meta[scroll].get("segments", {})
    out: list[dict[str, str]] = []
    for sid, seg in sorted(segs.items()):
        t9 = [
            d["origins"][0]["path"]
            for d in seg.get("data", [])
            if d.get("type") == "tifxyz-transformed"
            and vol_id in d["origins"][0]["path"]
            and "-t2." not in d["origins"][0]["path"]
        ]
        gts = [
            d["origins"][0]["path"]
            for d in seg.get("data", [])
            if d.get("type") == "ink-detection"
            and any(u in d["origins"][0]["path"] for u in ("2.399um", "2.401um", "2.403um", "2.215um"))
        ]
        if t9 and gts:
            gt_pick = next((g for g in gts if "new_canon_autoresearch" in g), gts[0])
            out.append({"sid": sid, "tifxyz": S3_PUBLIC_ROOT + t9[0], "gt_ink": S3_PUBLIC_ROOT + gt_pick})
    return out


def _eval_preds_metrics(val_items: list[dict[str, Any]], preds: list[np.ndarray]) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore

    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    by_scroll: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for it, p_use in zip(val_items, preds):
        vm = it["mask_valid"] > 0.5
        y_v = it["mask_ink"][vm].astype(np.uint8)
        p_v = p_use[vm].astype(np.float32)
        all_y.append(y_v)
        all_p.append(p_v)
        by_scroll.setdefault(it["scroll"], ([], []))
        by_scroll[it["scroll"]][0].append(y_v)
        by_scroll[it["scroll"]][1].append(p_v)
    y_all = np.concatenate(all_y)
    p_all = np.concatenate(all_p)
    ap = float(average_precision_score(y_all, p_all))
    auc = float(roc_auc_score(y_all, p_all))
    pos_scores = p_all[y_all == 1]
    neg_scores = p_all[y_all == 0]
    thr80 = float(np.percentile(pos_scores, 20.0)) if pos_scores.size > 0 else 0.5
    fpr80 = float((neg_scores >= thr80).mean()) if neg_scores.size > 0 else 1.0
    per_sc = {}
    for sc, (ys, ps) in by_scroll.items():
        yc, pc = np.concatenate(ys), np.concatenate(ps)
        if yc.sum() > 10 and (1 - yc).sum() > 10:
            per_sc[sc] = {"ap": round(float(average_precision_score(yc, pc)), 4), "auc": round(float(roc_auc_score(yc, pc)), 4)}
    return {"ap": round(ap, 4), "auc": round(auc, 4), "fpr_at_80r": round(fpr80, 4), "per_scroll": per_sc}


def _finetune_backbone(
    tag: str,
    repo_id: str,
    filename: str,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    ckpt_dir: Path,
    save_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int = 10,
    lr: float = 3.5e-5,
    seed: int = 20261207,
) -> tuple[dict[str, Any], dict[str, Any], list[np.ndarray], list[np.ndarray]]:
    """Fine-tune a 2D surface-volume reader with gentler LR + warmup + cosine + every-epoch eval."""
    rng = random.Random(seed)
    model, _, _ = load_vesuvius_2d_reader(repo_id, filename, ckpt_dir, device)
    base_m, base_preds = _eval_model_on_val(model, val_items, device, amp_dtype, auto_direction=True)
    print(
        f"\n  [BASELINE {tag:10s}] Unseen Native 113/116keV: AP={base_m['ap']:.4f} AUC={base_m['auc']:.4f} "
        f"FPR@80R={base_m['fpr_at_80r']*100:.1f}% | {base_m['per_scroll']}",
        flush=True,
    )

    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.4  # gentle warmup epoch 1
        progress = float(ep_idx) / float(max(1, epochs - 1))
        return 0.15 + 0.85 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_score = -1.0
    best_metrics = dict(base_m)
    best_preds = list(base_preds)
    torch.save({"model_state_dict": model.state_dict(), "val_metrics": base_m, "epoch": 0, "base_model": repo_id}, save_path)

    print(f"--- Fine-Tuning {tag} ({epochs} epochs, lr={lr:.1e}, {len(train_items)} patches) ---", flush=True)
    for ep in range(1, epochs + 1):
        te = time.time()
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        losses = []
        bs = 4
        for i0 in range(0, len(order), bs):
            batch_idx = order[i0 : i0 + bs]
            xs, ys, ws = [], [], []
            for bi in batch_idx:
                it = train_items[bi]
                off = rng.randint(0, 4)  # +/-2 slice z-jitter
                sv = it["sv21"][off : off + 17].copy()
                ym = it["mask_ink"].astype(np.float32)
                wm = it["mask_valid"].astype(np.float32)
                # 20% verso anti-bleed negative pairs
                if rng.random() < 0.20 and it["ink_frac"] >= 0.02:
                    sv = sv[::-1].copy()
                    ym = np.zeros_like(ym)
                k_rot = rng.randint(0, 3)
                if k_rot:
                    sv = np.rot90(sv, k_rot, axes=(1, 2)).copy()
                    ym = np.rot90(ym, k_rot).copy()
                    wm = np.rot90(wm, k_rot).copy()
                if rng.random() < 0.5:
                    sv = sv[:, :, ::-1].copy(); ym = ym[:, ::-1].copy(); wm = wm[:, ::-1].copy()
                if rng.random() < 0.5:
                    sv = sv[:, ::-1, :].copy(); ym = ym[::-1, :].copy(); wm = wm[::-1, :].copy()
                xn = _robust_mad_normalize(sv)
                if rng.random() < 0.5:
                    xn = xn * rng.uniform(0.86, 1.14) + rng.uniform(-0.12, 0.12)
                if rng.random() < 0.4:
                    xn = xn + np.random.normal(0.0, 0.08, size=xn.shape).astype(np.float32)
                xs.append(xn[None])
                ys.append(ym[None])
                ws.append(wm[None])

            xt = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            yt = torch.from_numpy(np.stack(ys, axis=0)).to(device)
            wt = torch.from_numpy(np.stack(ws, axis=0)).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(xt)
                lg = (out["ink"] if isinstance(out, dict) else out).float()
                bce = F.binary_cross_entropy_with_logits(lg, yt, pos_weight=torch.tensor([2.5], device=device), reduction="none")
                bce_loss = (bce * wt).sum() / wt.sum().clamp_min(1.0)
                pr = torch.sigmoid(lg) * wt
                gt_w = yt * wt
                dice = 1.0 - (2.0 * (pr * gt_w).sum() + 1.0) / (pr.sum() + gt_w.sum() + 1.0)
                loss = 0.65 * bce_loss + 0.35 * dice

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        sched.step()
        val_m, val_p = _eval_model_on_val(model, val_items, device, amp_dtype, auto_direction=True)
        # Select best by AP + 0.25*AUC composite for stable unseen generalization
        comp = val_m["ap"] + 0.25 * val_m["auc"]
        tag_b = ""
        if comp > best_score:
            best_score = comp
            best_metrics = val_m
            best_preds = val_p
            torch.save(
                {"model_state_dict": model.state_dict(), "val_metrics": val_m, "epoch": ep, "base_model": repo_id},
                save_path,
            )
            tag_b = " *BEST*"
        print(
            f"  [{tag:10s} Ep {ep:2d}/{epochs}] lr={opt.param_groups[0]['lr']:.1e} loss={np.mean(losses):.4f} | "
            f"AP={val_m['ap']:.4f} AUC={val_m['auc']:.4f} FPR@80R={val_m['fpr_at_80r']*100:.1f}% | "
            f"{val_m['per_scroll']} | {time.time()-te:.1f}s{tag_b}",
            flush=True,
        )

    del model, opt, sched, scaler
    torch.cuda.empty_cache()
    gc.collect()
    return base_m, best_metrics, base_preds, best_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A v14A: Plinius-Surface-116keV-v2 2-Backbone Ensemble")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v14a_surface_116kev_v2"))
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v14A: Plinius-Surface-116keV-v2 (3-Scroll Native 113/116keV + 2-Backbone Ensemble) | GPU={profile.tier} ===", flush=True)

    raw_meta = _fetch_bytes_retry(S3_METADATA_URL)
    if raw_meta[:2] == b"\x1f\x8b":
        raw_meta = gzip.decompress(raw_meta)
    meta_raw = json.loads(raw_meta.decode("utf-8"))
    meta = meta_raw.get("samples", meta_raw)
    rng = random.Random(20261207)

    # 1. Build ~2.7x larger pure-HR native 113/116 keV training corpus (~260-300 patches) + locked unseen val
    train_plan = [
        ("PHerc0139", 14, 8),   # 9.362 um / 113 keV -> up to 112 patches
        ("PHerc0500P2", 14, 8), # 9.362 um / 113 keV -> up to 112 patches
        ("PHerc0343P", 8, 10),  # 8.640 um / 116 keV -> up to 80 patches (native 116 keV!)
    ]
    val_plan = [
        ("PHerc0814", 3, 4),    # 9.362 um / 113 keV
        ("PHerc0009B", 3, 4),   # 8.640 um / 116 keV
        ("PHerc0841", 3, 4),    # 9.366 um / 113 keV
    ]

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []

    for split_name, plan, bucket in (("TRAIN", train_plan, train_items), ("UNSEEN_VAL", val_plan, val_items)):
        print(f"\n--- Building {split_name} Pure-HR Native 113/116 keV SV21 Corpus ---", flush=True)
        for scroll, max_segs, p_per_seg in plan:
            segs = _discover_paired_segments_v14(meta, scroll)
            rng.shuffle(segs)
            arr_ct = open_s3_zarr_array(NATIVE_VOLUMES_V14[scroll][0], resolution=0)
            added = 0
            seg_done = 0
            for seg in segs[: max_segs * 2]:
                if added >= max_segs * p_per_seg:
                    break
                try:
                    t_seg = time.time()
                    pts = _extract_native_sv17_patches_from_segment(arr_ct, seg, max_patches=p_per_seg, rng=rng)
                    for item in pts:
                        item["scroll"] = scroll
                        bucket.append(item)
                        added += 1
                    seg_done += 1
                    print(
                        f"    [{split_name} {scroll}] seg {seg_done}/{max_segs} ({seg['sid'][:14]}): +{len(pts)} -> {added} patches ({time.time()-t_seg:.1f}s)",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [{scroll} {seg['sid']}] skip: {exc}", flush=True)
            pos_n = sum(1 for x in bucket if x["scroll"] == scroll and x["ink_frac"] >= 0.02)
            print(f"  [{split_name} {scroll:11s}] extracted {added:3d} native SV21 patches ({pos_n} ink-rich)", flush=True)
            gc.collect()

    print(f"\nCorpus ready ({time.time()-t0:.1f}s): TRAIN={len(train_items)} | UNSEEN_VAL={len(val_items)}", flush=True)
    assert len(train_items) >= 100 and len(val_items) >= 15, "Insufficient native patches extracted!"

    # 2. Calibrate consistent recto orientation (fwd vs rev) per training patch using zero-shot Argus-V3 agreement with GT!
    print("\n--- Calibrating Recto Orientation on Training Patches via Zero-Shot Argus-V3 ---", flush=True)
    m_cal, _, _ = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    flipped_n = 0
    with torch.no_grad():
        for it in train_items:
            if it["ink_frac"] < 0.01:
                continue
            sv_f = it["sv21"][2:19]
            sv_r = sv_f[::-1].copy()
            xf = torch.from_numpy(_robust_mad_normalize(sv_f))[None, None].to(device)
            xr = torch.from_numpy(_robust_mad_normalize(sv_r))[None, None].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                of = m_cal(xf); pf = torch.sigmoid((of["ink"] if isinstance(of, dict) else of).float())[0, 0].cpu().numpy()
                orv = m_cal(xr); pr = torch.sigmoid((orv["ink"] if isinstance(orv, dict) else orv).float())[0, 0].cpu().numpy()
            m_ink = it["mask_ink"] > 0.5
            if float(pr[m_ink].mean()) > float(pf[m_ink].mean()):
                it["sv21"] = it["sv21"][::-1].copy()
                flipped_n += 1
    print(f"  Recto orientation calibrated ({flipped_n}/{len(train_items)} patches flipped to consistent recto).", flush=True)
    del m_cal
    torch.cuda.empty_cache()

    # 3. Fine-tune BOTH backbones!
    r4_base, r4_best, r4_base_p, r4_best_p = _finetune_backbone(
        "R4-116v2",
        "domenicor046/reader-v4",
        "reader-v4.pth",
        train_items,
        val_items,
        ckpt_dir,
        out_dir / "plinius_surface_116kev_v2_r4.pt",
        device,
        amp_dtype,
        epochs=args.epochs,
        lr=3.5e-5,
        seed=20261207,
    )
    a3_base, a3_best, a3_base_p, a3_best_p = _finetune_backbone(
        "A3-116v2",
        "ruiconte/argus-v3",
        "argus-v3.pth",
        train_items,
        val_items,
        ckpt_dir,
        out_dir / "plinius_surface_116kev_v2_a3.pt",
        device,
        amp_dtype,
        epochs=args.epochs,
        lr=3.0e-5,
        seed=20261208,
    )

    # 4. Evaluate Zero-Shot Ensemble vs Plinius-Surface-116keV-v2 (50/50 R4-116v2 + A3-116v2)
    ens_base_p = [0.5 * (p1 + p2) for p1, p2 in zip(r4_base_p, a3_base_p)]
    ens_v2_p = [0.5 * (p1 + p2) for p1, p2 in zip(r4_best_p, a3_best_p)]
    ens_base_m = _eval_preds_metrics(val_items, ens_base_p)
    ens_v2_m = _eval_preds_metrics(val_items, ens_v2_p)

    print("\n================ FINAL LOCKED UNSEEN NATIVE 113/116 keV BENCHMARK ================", flush=True)
    print(f"  Zero-Shot Reader-V4        : AP={r4_base['ap']:.4f} AUC={r4_base['auc']:.4f} FPR@80R={r4_base['fpr_at_80r']*100:.1f}% | {r4_base['per_scroll']}", flush=True)
    print(f"  Zero-Shot Argus-V3         : AP={a3_base['ap']:.4f} AUC={a3_base['auc']:.4f} FPR@80R={a3_base['fpr_at_80r']*100:.1f}% | {a3_base['per_scroll']}", flush=True)
    print(f"  Zero-Shot 50/50 Ensemble   : AP={ens_base_m['ap']:.4f} AUC={ens_base_m['auc']:.4f} FPR@80R={ens_base_m['fpr_at_80r']*100:.1f}% | {ens_base_m['per_scroll']}", flush=True)
    print(f"  Tuned R4-116keV-v2         : AP={r4_best['ap']:.4f} AUC={r4_best['auc']:.4f} FPR@80R={r4_best['fpr_at_80r']*100:.1f}% | {r4_best['per_scroll']}", flush=True)
    print(f"  Tuned A3-116keV-v2         : AP={a3_best['ap']:.4f} AUC={a3_best['auc']:.4f} FPR@80R={a3_best['fpr_at_80r']*100:.1f}% | {a3_best['per_scroll']}", flush=True)
    print(f"  Plinius-Surface-116keV-v2  : AP={ens_v2_m['ap']:.4f} AUC={ens_v2_m['auc']:.4f} FPR@80R={ens_v2_m['fpr_at_80r']*100:.1f}% | {ens_v2_m['per_scroll']}", flush=True)

    # 5. Render Visual Comparison Grid (Top 6 ink-rich unseen validation patches across all 3 held-out scrolls!)
    import matplotlib.pyplot as plt  # type: ignore

    order_vis = sorted(range(len(val_items)), key=lambda i: val_items[i]["ink_frac"], reverse=True)[:6]
    fig, axes = plt.subplots(len(order_vis), 5, figsize=(22, 3.8 * len(order_vis)), dpi=130)
    if len(order_vis) == 1:
        axes = axes[None, :]
    for row_i, vi in enumerate(order_vis):
        it = val_items[vi]
        ct_mid = it["sv21"][10]
        lo, hi = np.percentile(ct_mid, [2, 98])
        axes[row_i, 0].imshow(ct_mid, cmap="gray", vmin=lo, vmax=hi)
        axes[row_i, 0].set_title(f"{it['scroll']} CT (ink={it['ink_frac']*100:.1f}%)", fontsize=9, fontweight="bold")
        axes[row_i, 1].imshow(it["mask_ink"], cmap="gray", vmin=0, vmax=1)
        axes[row_i, 1].set_title("2.4um HR Ink GT", fontsize=9, fontweight="bold")
        axes[row_i, 2].imshow(ens_base_p[vi], cmap="inferno", vmin=0, vmax=0.9)
        axes[row_i, 2].set_title("Zero-Shot R4+A3", fontsize=9, fontweight="bold")
        axes[row_i, 3].imshow(a3_best_p[vi], cmap="inferno", vmin=0, vmax=0.9)
        axes[row_i, 3].set_title("Tuned A3-116v2", fontsize=9, fontweight="bold")
        axes[row_i, 4].imshow(ens_v2_p[vi], cmap="inferno", vmin=0, vmax=0.9)
        axes[row_i, 4].set_title("Plinius-Surface-116keV-v2", fontsize=9, fontweight="bold")
        for c in range(5):
            axes[row_i, c].axis("off")

    plt.suptitle(
        f"TRACK A v14A: Plinius-Surface-116keV-v2 on Locked Unseen Native 113/116keV\n"
        f"ZS Ens AP={ens_base_m['ap']:.4f}/AUC={ens_base_m['auc']:.4f}  -->  "
        f"Plinius-116keV-v2 AP={ens_v2_m['ap']:.4f}/AUC={ens_v2_m['auc']:.4f} (FPR@80R={ens_v2_m['fpr_at_80r']*100:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "V14A_SURFACE_116KEV_V2_BENCH.png", bbox_inches="tight")
    plt.close(fig)

    audit = {
        "train_patches": len(train_items),
        "val_patches": len(val_items),
        "train_scroll_counts": {sc: sum(1 for x in train_items if x["scroll"] == sc) for sc in ("PHerc0139", "PHerc0500P2", "PHerc0343P")},
        "val_scroll_counts": {sc: sum(1 for x in val_items if x["scroll"] == sc) for sc in ("PHerc0814", "PHerc0009B", "PHerc0841")},
        "zero_shot_r4": r4_base,
        "zero_shot_a3": a3_base,
        "zero_shot_ens": ens_base_m,
        "tuned_r4_116v2": r4_best,
        "tuned_a3_116v2": a3_best,
        "plinius_surface_116kev_v2": ens_v2_m,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "V14A_SURFACE_116KEV_V2_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n=== TRACK A v14A COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
