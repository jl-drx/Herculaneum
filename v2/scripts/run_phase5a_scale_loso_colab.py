"""Phase 5A Entrypoint: 2.2x Multi-Scale Data Scale-Up (808 crops) + Giant-Scroll LOSO CV + Two-Faced Plinius-DINO-9.6um v2.

De-risks the Plinius-3D-v3 architecture on L4-24GB before spending Colab Pro A100 compute:
1. Materializes & caches 576 (9.6 um) + 232 (4.8 um) = 808 spatially stratified multi-scale training crops
   to Drive (`crops_9um_phase5_s505.tar` + `crops_4p8um_phase5_s505.tar`) for instant A100 reuse later.
2. Probes additional PR #2836-compliant Hugging Face 3D ViT backbones:
   - `scrollprize/dinovol_v2_ps8_supcon3class_step362500`
   - `scrollprize/g256_compassrope_qknorm_step_781000`
3. Runs strict Leave-One-Scroll-Out (LOSO) generalization benchmarks on our two largest held-out scrolls:
   - Fold A: Hold out ALL 140 crops of `PHerc0139` (354 ink scribbles, 1,582 no-ink) — B0 vs Plinius-DINO-v2
   - Fold B: Hold out ALL 140 crops of `PHercParis4` (495 ink scribbles, 1,341 no-ink) — B0 vs Plinius-DINO-v2
4. Trains full 808-crop `Plinius-DINO-9.6um-v2` with `pherc1667-two-faced` 3-class sheet-face auxiliary
   supervision (`[air, verso, recto]`) and sweeps the extended Cross-Architecture Plinius-3D Ensemble
   (CNN fs2 + CNN fs4 + Two-Faced 3D ViT up to 60% ViT weight) on the locked Phase 3/4 unseen split.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import random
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
from herculaneum_v2.colab_runtime import AtomicCheckpointManager, select_gpu_profile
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
from herculaneum_v2.phase3_pipeline import (
    FLIP_COMBINATIONS_8X,
    evaluate_stos_with_tta,
    materialize_phase3_dataset,
)
from herculaneum_v2.plinius import (
    STOS_CLS_TO_SHEET_CLS,
    load_two_faced_points_l2,
    parse_crop_origin_zyx,
    sample_air_void_rim_negatives,
)
from herculaneum_v2.plinius_v2 import (
    PliniusV2Model,
    evaluate_plinius_v2_with_tta,
    goldilocks_bce,
    materialize_4p8um_train_crops,
)
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import CropSample, _augment_3d_crop


class PliniusDino9p6V2Model(nn.Module):
    """Two-Faced 3D ViT + PointDenseHead ink + sheet-face detector built on DINOVOL-9.6um."""

    def __init__(self, loaded: LoadedDinovol, unfreeze_last_blocks: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        if loaded.dense_head is None:
            raise RuntimeError("PliniusDino9p6V2Model requires dense_head enabled")
        self.backbone = loaded.backbone
        self.dense_head = loaded.dense_head
        self.patch_size = loaded.patch_size
        self.in_dim = int(loaded.ink_dim + loaded.obj_dim + loaded.trunk_dim + loaded.embed_dim)

        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.dense_head.parameters():
            p.requires_grad_(True)

        self.unfrozen_backbone_params: list[nn.Parameter] = []
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is not None and unfreeze_last_blocks > 0:
            for blk in list(blocks)[-unfreeze_last_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
                    self.unfrozen_backbone_params.append(p)
        for attr in ("norm", "fc_norm"):
            mod = getattr(self.backbone, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    self.unfrozen_backbone_params.append(p)

        self.linear = nn.Linear(self.in_dim, 1)
        self.res_mlp = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Dropout(dropout),
            nn.Linear(self.in_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

        # Auxiliary 3-class sheet-face head [air, verso, recto] sharing zero extra ViT FLOPs
        self.sheet_head = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

    def extract_point_embeddings(self, ct_BDHW: torch.Tensor, pts_list: list[torch.Tensor]) -> list[torch.Tensor]:
        B, D, H, W = ct_BDHW.shape
        pz, py, px = self.patch_size
        token_shape = (D // pz, H // py, W // px)
        x = ct_BDHW.float().unsqueeze(1)  # raw [0, 1] CT

        captured_trunk: list[torch.Tensor] = []

        def _trunk_hook(_mod: Any, _inp: Any, output: torch.Tensor) -> None:
            captured_trunk.append(output)

        handle = self.dense_head.trunk_norm.register_forward_hook(_trunk_hook)
        try:
            out = self.backbone.forward_features(x)
            skips = out["embed_skips"]
            patch_tokens = out.get("x_norm_patchtokens")
            if patch_tokens is None:
                patch_tokens = out.get("patch_tokens")
            if patch_tokens is None:
                n_patches = token_shape[0] * token_shape[1] * token_shape[2]
                full = out.get("x_prenorm") or out.get("x_norm")
                patch_tokens = full[:, -n_patches:, :]
            token_grid = patch_tokens.reshape(B, *token_shape, patch_tokens.shape[-1])

            feats: list[torch.Tensor] = []
            for k, pts in enumerate(pts_list):
                captured_trunk.clear()
                pts_b = pts.unsqueeze(0).to(device=ct_BDHW.device, dtype=torch.float32)
                skips_k = [s[k : k + 1] for s in skips]
                res_k = self.dense_head.forward_points(
                    token_grid[k : k + 1],
                    skips_k,
                    pts_b,
                    (D, H, W),
                )
                parts = [res_k["ink"][0], res_k["dense"][0]]
                if captured_trunk:
                    parts.append(captured_trunk[-1][0])
                parts.append(res_k["tokens"][0])
                feats.append(torch.cat(parts, dim=-1))
        finally:
            handle.remove()
        return feats

    def forward_ink(self, ct_BDHW: torch.Tensor, pts_list: list[torch.Tensor]) -> torch.Tensor:
        all_f = torch.cat(self.extract_point_embeddings(ct_BDHW, pts_list), dim=0)
        return (self.linear(all_f) + self.res_mlp(all_f)).squeeze(-1)

    def forward_ink_and_sheet(
        self,
        ct_BDHW: torch.Tensor,
        ink_pts_list: list[torch.Tensor],
        sheet_pts_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = [torch.cat([ip, sp], dim=0) for ip, sp in zip(ink_pts_list, sheet_pts_list)]
        feats = self.extract_point_embeddings(ct_BDHW, combined)
        ink_f, sh_f = [], []
        for f, ip in zip(feats, ink_pts_list):
            n_i = ip.shape[0]
            ink_f.append(f[:n_i])
            sh_f.append(f[n_i:])
        ink_cat = torch.cat(ink_f, dim=0)
        sh_cat = torch.cat(sh_f, dim=0)
        ink_lg = (self.linear(ink_cat) + self.res_mlp(ink_cat)).squeeze(-1)
        sh_lg = self.sheet_head(sh_cat)
        return ink_lg, sh_lg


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


def evaluate_plinius_dino_v2(
    model: PliniusDino9p6V2Model,
    samples: list[CropSample],
    *,
    device: torch.device,
    amp_dtype: Any,
    use_8x_tta: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    flips = FLIP_COMBINATIONS_8X if use_8x_tta else ((False, False, False),)
    all_lg, all_y, all_cls, all_sc = [], [], [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            if pts_np.shape[0] == 0:
                continue
            side = ct_u8.shape[0]
            ct_base = ct_u8.astype(np.float32) / 255.0
            lg_acc = None
            for fz, fy, fx in flips:
                ct_f, pts_f = ct_base, pts_np.copy()
                for axis, do_flip in enumerate((fz, fy, fx)):
                    if do_flip:
                        ct_f = np.flip(ct_f, axis=axis)
                        pts_f[:, axis] = (side - 1.0) - pts_f[:, axis]
                ct_t = torch.from_numpy(ct_f.copy()).unsqueeze(0).to(device)
                pts_t = torch.from_numpy(pts_f).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg = model.forward_ink(ct_t, [pts_t])
                lg_acc = lg.float() if lg_acc is None else (lg_acc + lg.float())
            all_lg.append((lg_acc / float(len(flips))).cpu().numpy())
            all_y.append((cls_np == 1).astype(np.int32))
            all_cls.append(cls_np.astype(np.int16))
            all_sc.extend([s.scroll] * len(cls_np))

    lg_np = np.concatenate(all_lg, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    cls_np = np.concatenate(all_cls, axis=0)
    sc_np = np.asarray(all_sc)
    return _eval_logits(lg_np, y_np, cls_np, sc_np), {
        "logits": lg_np,
        "y": y_np,
        "cls": cls_np,
        "scroll": sc_np,
    }


def _sample_grid_trilinear(grid_BCDHW: torch.Tensor, pts_zyx: torch.Tensor, side: int) -> torch.Tensor:
    norm_zyx = (pts_zyx.float() / max(1.0, float(side - 1))) * 2.0 - 1.0
    norm_xyz = norm_zyx[:, [2, 1, 0]].view(1, 1, 1, -1, 3)
    sampled = F.grid_sample(grid_BCDHW.float(), norm_xyz, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled[0, :, 0, 0, :].transpose(0, 1).contiguous()


def probe_extra_dinovol_backbones(
    train_samples: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample],
    *,
    ckpt_dir: Path,
    device: torch.device,
    amp_dtype: Any,
) -> dict[str, Any]:
    """Probe additional PR #2836-compliant Hugging Face 3D ViT backbones (frozen linear probe)."""
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore

    candidates = [
        ("supcon3class", "scrollprize/dinovol_v2_ps8_supcon3class_step362500", None),
        ("g256_compass", FRONTIER_MODELS["dinovol_g256"].repo_id, FRONTIER_MODELS["dinovol_g256"].filename),
    ]
    results: dict[str, Any] = {}
    token = os.environ.get("HF_TOKEN")

    for tag, repo_id, fname in candidates:
        try:
            if fname is None:
                files = list_repo_files(repo_id, token=token)
                pts = [f for f in files if f.endswith(".pt") or f.endswith(".pth")]
                if not pts:
                    print(f"[probe:{tag}] No .pt/.pth found in {repo_id}: {files}")
                    continue
                # Prefer teacher checkpoint if multiple exist
                t_pts = [f for f in pts if "teacher" in f.lower()]
                fname = t_pts[0] if t_pts else pts[0]
            local_p = ckpt_dir / f"{tag}_{Path(fname).name}"
            if not local_p.exists():
                print(f"[probe:{tag}] Downloading {repo_id}/{fname} ...")
                dl = hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(ckpt_dir), token=token)
                local_p = Path(dl)

            loaded = load_dinovol_backbone(
                local_p, device=device, villa_root="/content/villa", freeze=True, load_dense_head=True
            )
            has_dh = loaded.dense_head is not None
            print(f"[probe:{tag}] Loaded {local_p.name} | step={loaded.step} | embed={loaded.embed_dim} | patch={loaded.patch_size} | dense_head={has_dh}")

            def _ext(samps: list[CropSample], max_pts: int, tta2: bool) -> dict[str, Any]:
                fl, yl, cl, sl = [], [], [], []
                with torch.no_grad():
                    for s in samps:
                        d = np.load(s.crop_path)
                        ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
                        if pts_np.shape[0] == 0:
                            continue
                        if max_pts and pts_np.shape[0] > max_pts:
                            rng = np.random.default_rng(2027)
                            idx = rng.choice(pts_np.shape[0], size=max_pts, replace=False)
                            pts_np, cls_np = pts_np[idx], cls_np[idx]
                        side = ct_u8.shape[0]
                        ct_base = ct_u8.astype(np.float32) / 255.0
                        vs = []
                        for zf in ((False, True) if tta2 else (False,)):
                            ct_d = np.flip(ct_base, axis=0).copy() if zf else ct_base
                            pts_d = pts_np.copy()
                            if zf:
                                pts_d[:, 0] = (side - 1.0) - pts_d[:, 0]
                            ct_t = torch.from_numpy(ct_d).unsqueeze(0).to(device)
                            pts_t = torch.from_numpy(pts_d).to(device)
                            if has_dh:
                                r = extract_dinovol_point_features(loaded, ct_t, [pts_t], amp_dtype=amp_dtype, norm_mode="none")
                                parts = [r["ink"], r["dense"]]
                                if "trunk" in r:
                                    parts.append(r["trunk"])
                                parts.append(r["tokens"])
                                vec = torch.cat(parts, dim=-1).float().cpu().numpy()
                            else:
                                g = extract_dinovol_grid(loaded, ct_t, amp_dtype=amp_dtype, norm_mode="none")
                                vec = _sample_grid_trilinear(g, pts_t, side=side).float().cpu().numpy()
                            vs.append(vec)
                        fl.append(np.mean(vs, axis=0))
                        yl.append((cls_np == 1).astype(np.int32))
                        cl.append(cls_np.astype(np.int16))
                        sl.extend([s.scroll] * len(cls_np))
                return {"X": np.concatenate(fl, 0), "y": np.concatenate(yl, 0), "cls": np.concatenate(cl, 0), "scroll": np.asarray(sl)}

            tr = _ext(train_samples, max_pts=350, tta2=False)
            va = _ext(val_samples, max_pts=0, tta2=True)
            vb = _ext(val_bleed_samples, max_pts=0, tta2=True)

            torch.manual_seed(2027)
            head = nn.Linear(tr["X"].shape[1], 1).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=8e-3, weight_decay=3e-2)
            Xtr = torch.from_numpy(tr["X"]).float().to(device)
            ytr = torch.from_numpy(tr["y"]).float().to(device)
            otr = torch.from_numpy(tr["cls"] >= 2).to(device)
            for _ in range(450):
                lg = head(Xtr).squeeze(-1)
                loss = goldilocks_bce(lg, ytr, pos_weight=0.70, neg_focal_gamma=0.5) + 0.50 * anti_bleed_penalty(lg, otr, margin=-3.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                va_lg = head(torch.from_numpy(va["X"]).float().to(device)).squeeze(-1).cpu().numpy()
                vb_lg = head(torch.from_numpy(vb["X"]).float().to(device)).squeeze(-1).cpu().numpy()

            mv = _eval_logits(va_lg, va["y"], va["cls"], va["scroll"])
            mb = _eval_logits(vb_lg, vb["y"], vb["cls"], vb["scroll"])
            br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
            print(
                f"  [probe:{tag:12s}] dim={tr['X'].shape[1]:4d} | AP={mv['equal_parent_ap']:.4f} | "
                f"AUC={mv['equal_parent_auc']:.4f} | FPR={mv['no_ink_fpr_at_05']:.4f} | "
                f"FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
            )
            results[tag] = {
                "repo_id": repo_id,
                "filename": fname,
                "has_dense_head": has_dh,
                "feat_dim": int(tr["X"].shape[1]),
                "val": mv,
                "val_bleed": mb,
                "val_logits": va_lg,
                "bleed_logits": vb_lg,
            }
            del loaded, head
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[probe:{tag}] skipped due to error: {exc}")
    return results


def train_plinius_dino_v2_run(
    *,
    run_name: str,
    dino_ckpt: Path,
    train_9um: list[CropSample],
    train_4p8um: list[CropSample],
    val_samples: list[CropSample],
    val_bleed_samples: list[CropSample] | None,
    two_faced_pts_l2: tuple[np.ndarray, np.ndarray] | None,
    out_dir: Path,
    device: torch.device,
    amp_dtype: Any,
    steps: int = 800,
    eval_every: int = 150,
    seed: int = 2027,
    log_wandb: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_amp = device.type == "cuda"

    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AtomicCheckpointManager(run_dir, keep_last_k=2)

    loaded = load_dinovol_backbone(
        dino_ckpt, device=device, villa_root="/content/villa", freeze=False, load_dense_head=True
    )
    model = PliniusDino9p6V2Model(loaded, unfreeze_last_blocks=2, dropout=0.15).to(device)

    def _preload(samples: list[CropSample], scale_mult: float) -> list[Any]:
        res = []
        n_tf_attached = 0
        for s in samples:
            d = np.load(s.crop_path)
            ct_u8, pts_np, cls_np = d["ct_u8"], d["pts_zyx"], d["cls_id"]
            side = ct_u8.shape[0]
            tf_pts = np.empty((0, 3), dtype=np.float32)
            tf_scls = np.empty((0,), dtype=np.int16)
            if s.scroll == "PHerc1667" and two_faced_pts_l2 is not None:
                origin = parse_crop_origin_zyx(s.crop_path)
                if origin is not None:
                    oz, oy, ox = origin
                    p_all, sc_all = two_faced_pts_l2
                    p_sc = p_all * scale_mult
                    in_box = (
                        (p_sc[:, 0] >= oz + 2) & (p_sc[:, 0] < oz + side - 2)
                        & (p_sc[:, 1] >= oy + 2) & (p_sc[:, 1] < oy + side - 2)
                        & (p_sc[:, 2] >= ox + 2) & (p_sc[:, 2] < ox + side - 2)
                    )
                    if np.any(in_box):
                        loc = (p_sc[in_box] - np.array([oz, oy, ox], dtype=np.float32)).astype(np.float32)
                        scl = sc_all[in_box].astype(np.int16)
                        if loc.shape[0] > 768:
                            idx_s = np.random.choice(loc.shape[0], size=768, replace=False)
                            loc, scl = loc[idx_s], scl[idx_s]
                        tf_pts, tf_scls = loc, scl
                        n_tf_attached += loc.shape[0]
            res.append((s.scroll, ct_u8, pts_np, cls_np, tf_pts, tf_scls))
        return res, n_tf_attached

    ram_9um, n_tf9 = _preload(train_9um, 1.0)
    ram_4p8um, n_tf4 = _preload(train_4p8um, 2.0)
    print(f"[{run_name}] Preloaded {len(ram_9um)} (9.6 um) + {len(ram_4p8um)} (4.8 um) crops | two-faced pts={n_tf9 + n_tf4:,}")

    head_params = list(model.linear.parameters()) + list(model.res_mlp.parameters()) + list(model.sheet_head.parameters())
    dense_params = list(model.dense_head.parameters())
    vit_params = model.unfrozen_backbone_params
    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 1.5e-3, "weight_decay": 2e-2},
            {"params": dense_params, "lr": 1.5e-4, "weight_decay": 1.5e-2},
            {"params": vit_params, "lr": 2.5e-5, "weight_decay": 1.5e-2},
        ]
    )
    warmup = max(30, steps // 16)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1.0, float(steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_keys}

    wb_run = None
    if log_wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project="herculaneum-v2-3d-ink",
                name=run_name,
                config={"steps": steps, "n_9um": len(ram_9um), "n_4p8um": len(ram_4p8um), "two_faced": True, "seed": seed},
                reinit="finish_previous",
            )
        except Exception as exc:
            print(f"[wandb] skipped: {exc}")

    def _eval_ema(use_8x: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
        orig = {k: model.state_dict()[k].detach().clone() for k in ema_state}
        model.load_state_dict(ema_state, strict=False)
        try:
            vm, rv = evaluate_plinius_dino_v2(model, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
            bm, rb = (
                evaluate_plinius_dino_v2(model, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=use_8x)
                if val_bleed_samples
                else (None, None)
            )
            return vm, rv, bm, rb
        finally:
            model.load_state_dict(orig, strict=False)

    batch_size = 2
    grad_accum = 2
    ema_decay = 0.985
    history = []

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss = tot_bce = tot_bleed = tot_sh = 0.0

        for _ in range(grad_accum):
            batch_items = [
                random.choice(ram_4p8um) if (ram_4p8um and random.random() < 0.25) else random.choice(ram_9um)
                for _ in range(batch_size)
            ]
            cts, ink_pts_l, y_l, off_l, sh_pts_l, sh_y_l = [], [], [], [], [], []
            for _, ct_u8, pts_np, cls_np, tf_pts, tf_scls in batch_items:
                n_stos = pts_np.shape[0]
                both_pts = np.concatenate([pts_np, tf_pts], axis=0) if tf_pts.shape[0] > 0 else pts_np
                ct_aug, val_m, both_c = _augment_3d_crop(ct_u8, both_pts, full_cube_symmetry=True)
                pts_c, tf_c = both_c[:n_stos], both_c[n_stos:]

                pos_i = np.where(cls_np == 1)[0]
                neg_i = np.where(cls_np == 0)[0]
                off_i = np.where(cls_np >= 2)[0]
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
                q_pts = pts_c[idx]
                q_y = (cls_np[idx] == 1).astype(np.float32)
                q_off = (cls_np[idx] >= 2)

                air_pts = sample_air_void_rim_negatives(
                    ct_aug, val_m, pts_c[pos_i] if pos_i.size > 0 else None, max_samples=24
                )
                if air_pts.shape[0] > 0:
                    q_pts = np.concatenate([q_pts, air_pts], axis=0)
                    q_y = np.concatenate([q_y, np.zeros((air_pts.shape[0],), dtype=np.float32)], axis=0)
                    q_off = np.concatenate([q_off, np.ones((air_pts.shape[0],), dtype=bool)], axis=0)

                sh_pts_parts = [pts_c[idx]]
                sh_y_parts = [np.asarray([STOS_CLS_TO_SHEET_CLS[int(c)] for c in cls_np[idx]], dtype=np.int64)]
                if air_pts.shape[0] > 0:
                    sh_pts_parts.append(air_pts)
                    sh_y_parts.append(np.zeros((air_pts.shape[0],), dtype=np.int64))
                if tf_c.shape[0] > 0:
                    n_tf = min(192, tf_c.shape[0])
                    tf_sel = np.random.choice(tf_c.shape[0], size=n_tf, replace=False)
                    sh_pts_parts.append(tf_c[tf_sel])
                    sh_y_parts.append(tf_scls[tf_sel].astype(np.int64))
                    tf_off = tf_scls[tf_sel] < 2
                    if np.any(tf_off):
                        tf_neg = tf_c[tf_sel][tf_off]
                        q_pts = np.concatenate([q_pts, tf_neg], axis=0)
                        q_y = np.concatenate([q_y, np.zeros((tf_neg.shape[0],), dtype=np.float32)], axis=0)
                        q_off = np.concatenate([q_off, np.ones((tf_neg.shape[0],), dtype=bool)], axis=0)

                cts.append(ct_aug)
                ink_pts_l.append(torch.from_numpy(q_pts).to(device))
                y_l.append(torch.from_numpy(q_y).to(device))
                off_l.append(torch.from_numpy(q_off).to(device))
                sh_pts_l.append(torch.from_numpy(np.concatenate(sh_pts_parts, axis=0)).to(device))
                sh_y_l.append(torch.from_numpy(np.concatenate(sh_y_parts, axis=0)).to(device))

            if not cts:
                continue
            ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
            y_t = torch.cat(y_l, dim=0)
            off_t = torch.cat(off_l, dim=0)
            sh_y_t = torch.cat(sh_y_l, dim=0)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ink_lg, sh_lg = model.forward_ink_and_sheet(ct_t, ink_pts_l, sh_pts_l)
                l_bce = goldilocks_bce(ink_lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5)
                l_bleed = anti_bleed_penalty(ink_lg, off_t, margin=-3.0)
                l_sh = F.cross_entropy(sh_lg.float(), sh_y_t)
                loss = (l_bce + 0.55 * l_bleed + 0.20 * l_sh) / float(grad_accum)
            loss.backward()
            tot_loss += float(loss.item())
            tot_bce += float(l_bce.item()) / float(grad_accum)
            tot_bleed += float(l_bleed.item()) / float(grad_accum)
            tot_sh += float(l_sh.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            sd = model.state_dict()
            for k in ema_state:
                v = sd[k]
                if v.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v)

        if step % 100 == 0:
            print(
                f"[{run_name}] step={step}/{steps} | loss={tot_loss:.4f} "
                f"(bce={tot_bce:.4f}, bleed={tot_bleed:.4f}, sheet={tot_sh:.4f}) | elapsed={time.time()-t0:.1f}s"
            )

        if step % eval_every == 0 or step == steps:
            vm, _, bm, _ = _eval_ema(use_8x=False)
            ap = float(vm["equal_parent_ap"] or 0.0)
            auc = float(vm["equal_parent_auc"] or 0.0)
            fpr = float(vm["no_ink_fpr_at_05"] or 0.0)
            br = (bm.get("anti_bleed") or {}).get("recto_to_neighbor_ratio") if bm else None
            history.append({"step": step, "val": vm, "val_bleed": bm})
            print(
                f"[{run_name}] EVAL step={step} | AP={ap:.4f} | AUC={auc:.4f} | "
                f"FPR={fpr:.4f} | FPR@80R={vm.get('fpr_at_80_recall')} | bleed={br}"
            )
            if wb_run:
                wb_run.log({"step": step, "val/ap": ap, "val/auc": auc, "val/fpr": fpr, "val/fpr80": vm.get("fpr_at_80_recall"), "val/bleed": br})
            sel_score = 0.60 * ap + 0.40 * auc - 0.15 * max(0.0, fpr - 0.06)
            buf = io.BytesIO()
            torch.save(
                {
                    "step": step,
                    "run_name": run_name,
                    "trainable_state": {k: v.cpu() for k, v in ema_state.items()},
                    "val_metrics": vm,
                    "val_bleed_metrics": bm,
                },
                buf,
            )
            ckpt_mgr.save_blob(step, buf.getvalue(), metric_value=sel_score, higher_is_better=True)

    best_ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["trainable_state"], strict=False)
    v8_m, rv = evaluate_plinius_dino_v2(model, val_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    b8_m, rb = (
        evaluate_plinius_dino_v2(model, val_bleed_samples, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        if val_bleed_samples
        else (None, None)
    )
    b8_r = (b8_m.get("anti_bleed") or {}).get("recto_to_neighbor_ratio") if b8_m else None
    print(
        f"[{run_name}] BEST (step={best_ck['step']}) 8x TTA | AP={v8_m['equal_parent_ap']:.4f} | "
        f"AUC={v8_m['equal_parent_auc']:.4f} | FPR={v8_m['no_ink_fpr_at_05']:.4f} | "
        f"FPR@80R={v8_m.get('fpr_at_80_recall')} | bleed={b8_r}"
    )
    if wb_run:
        wb_run.log({"final/ap_8x": v8_m["equal_parent_ap"], "final/auc_8x": v8_m["equal_parent_auc"], "final/fpr_8x": v8_m["no_ink_fpr_at_05"], "final/bleed_8x": b8_r})
        wb_run.finish()

    del model, loaded
    torch.cuda.empty_cache()
    return {
        "run_name": run_name,
        "best_step": int(best_ck["step"]),
        "best_ckpt_path": str(run_dir / "best.pt"),
        "val_8x": v8_m,
        "bleed_8x": b8_m,
        "raw_val_8x": rv,
        "raw_bleed_8x": rb,
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_b" / "phase5a_scale_loso"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    two_faced_dir = cache_dir / "stos_datasets" / "pherc1667-two-faced"
    stos_ckpt = ckpt_dir / "stos-25.57m-linear-fs4.pt"
    dino_pin = FRONTIER_MODELS["dinovol_9p6um"]
    dino_ckpt = ckpt_dir / dino_pin.filename

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== PHASE 5A: 808-CROP SCALE-UP + GIANT-SCROLL LOSO CV + TWO-FACED PLINIUS-DINO-v2 | GPU={profile.tier} ===")

    # 1. Restore locked Phase 3 val split (for apples-to-apples comparisons across all phases!)
    splits_p3 = materialize_phase3_dataset(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_9um_phase3",
        drive_tar_path=drive_root / "cache" / "crops_9um_phase3_s101.tar",
        crop_side=128,
        seed=101,
        max_workers=8,
    )
    locked_val = splits_p3["val"]
    locked_bleed = splits_p3["val_bleed"]

    # 2. Materialize & cache 808-crop multi-scale Phase 5 dataset (576 @ 9.6 um + 232 @ 4.8 um)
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
    train_4p8_p5 = materialize_4p8um_train_crops(
        parquet_path=parquet_path,
        cache_dir=cache_dir / "crops_4p8um_phase5",
        drive_tar_path=drive_root / "cache" / "crops_4p8um_phase5_s505.tar",
        train_counts={"PHerc1667": 96, "PHerc0139": 64, "PHercParis4": 64, "PHerc0500P2": 8},
        crop_side=128,
        seed=505,
        max_workers=12,
    )
    two_faced_pts_l2 = load_two_faced_points_l2(two_faced_dir, max_z_l2=6272.0) if two_faced_dir.exists() else None

    # 3. Part 1: Probe extra PR #2836-compliant 3D ViT backbones (supcon3class, g256_compass)
    print("\n=== PART 1: PROBING EXTRA PR #2836 3D ViT BACKBONES ===")
    extra_probes = probe_extra_dinovol_backbones(
        splits_p3["train"], locked_val, locked_bleed, ckpt_dir=ckpt_dir, device=device, amp_dtype=amp_dtype
    )

    # 4. Part 2: Strict Leave-One-Scroll-Out (LOSO) CV on Giant Scrolls (PHerc0139 & PHercParis4)
    print("\n=== PART 2: GIANT-SCROLL LEAVE-ONE-SCROLL-OUT (LOSO) GENERALIZATION PROOF ===")
    sm = load_stos_model_module("/content/villa")
    b0_model, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    b0_model.eval()

    loso_summary: dict[str, Any] = {}
    for holdout_scroll in ("PHerc0139", "PHercParis4"):
        ho_val = [s for s in splits_p5["train"] if s.scroll == holdout_scroll]
        ho_tr_9 = [s for s in splits_p5["train"] if s.scroll != holdout_scroll]
        ho_tr_4 = [s for s in train_4p8_p5 if s.scroll != holdout_scroll]
        b0_m, _ = evaluate_stos_with_tta(b0_model, sm, ho_val, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
        print(
            f"\n[LOSO holdout={holdout_scroll} ({len(ho_val)} unseen crops)] "
            f"Official B0 stos: AP={b0_m['equal_parent_ap']:.4f} | AUC={b0_m['equal_parent_auc']:.4f} | "
            f"FPR={b0_m['no_ink_fpr_at_05']:.4f} | FPR@80R={b0_m.get('fpr_at_80_recall')}"
        )
        res_ho = train_plinius_dino_v2_run(
            run_name=f"LOSO_holdout_{holdout_scroll}",
            dino_ckpt=dino_ckpt,
            train_9um=ho_tr_9,
            train_4p8um=ho_tr_4,
            val_samples=ho_val,
            val_bleed_samples=None,
            two_faced_pts_l2=two_faced_pts_l2,
            out_dir=out_dir,
            device=device,
            amp_dtype=amp_dtype,
            steps=450,
            eval_every=150,
            seed=2027,
            log_wandb=True,
        )
        loso_summary[holdout_scroll] = {
            "n_holdout_crops": len(ho_val),
            "b0_official": b0_m,
            "plinius_dino_v2_8x": res_ho["val_8x"],
            "delta_ap_vs_b0": round(float(res_ho["val_8x"]["equal_parent_ap"]) - float(b0_m["equal_parent_ap"]), 4),
            "delta_auc_vs_b0": round(float(res_ho["val_8x"]["equal_parent_auc"]) - float(b0_m["equal_parent_auc"]), 4),
        }
        print(
            f">>> LOSO {holdout_scroll} DELTA vs B0: "
            f"AP {b0_m['equal_parent_ap']:.4f} -> {res_ho['val_8x']['equal_parent_ap']:.4f} "
            f"({loso_summary[holdout_scroll]['delta_ap_vs_b0']:+.4f}) | "
            f"AUC {b0_m['equal_parent_auc']:.4f} -> {res_ho['val_8x']['equal_parent_auc']:.4f} "
            f"({loso_summary[holdout_scroll]['delta_auc_vs_b0']:+.4f})"
        )

    del b0_model
    torch.cuda.empty_cache()

    # 5. Part 3: Full 808-Crop Two-Faced Plinius-DINO-9.6um-v2 on Locked Unseen Scrolls + Cross-Arch Ensemble
    print("\n=== PART 3: FULL 808-CROP TWO-FACED PLINIUS-DINO-9.6um-v2 ===")
    full_v2 = train_plinius_dino_v2_run(
        run_name="Plinius-DINO-9p6um-v2-808crops-TwoFaced",
        dino_ckpt=dino_ckpt,
        train_9um=splits_p5["train"],
        train_4p8um=train_4p8_p5,
        val_samples=locked_val,
        val_bleed_samples=locked_bleed,
        two_faced_pts_l2=two_faced_pts_l2,
        out_dir=out_dir,
        device=device,
        amp_dtype=amp_dtype,
        steps=900,
        eval_every=150,
        seed=2027,
        log_wandb=True,
    )

    member_val: dict[str, np.ndarray] = {"dino_v2_808": full_v2["raw_val_8x"]["logits"]}
    member_bleed: dict[str, np.ndarray] = {"dino_v2_808": full_v2["raw_bleed_8x"]["logits"]}
    for tag, info in extra_probes.items():
        if float(info["val"]["equal_parent_ap"] or 0.0) >= 0.55:
            member_val[f"probe_{tag}"] = info["val_logits"]
            member_bleed[f"probe_{tag}"] = info["bleed_logits"]

    # Load existing CNN branches (Plinius-v2 fs2 + P3B fs4) for extended Cross-Arch sweep
    v2_path = drive_root / "track_b" / "phase4b_plinius_v2_hires" / "Plinius-3D-v2-HiRes-fs2" / "best.pt"
    if v2_path.exists():
        sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(v2_path, map_location="cpu", weights_only=False)
        m2 = PliniusV2Model(sb, skip_channels=int(ck.get("skip_channels", 24))).to(device)
        m2.load_state_dict(ck["plinius_v2_state"], strict=True)
        _, rv = evaluate_plinius_v2_with_tta(m2, sm, locked_val, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_plinius_v2_with_tta(m2, sm, locked_bleed, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val["plinius_v2_fs2"] = rv["logits"]
        member_bleed["plinius_v2_fs2"] = rb["logits"]
        del m2, sb
        torch.cuda.empty_cache()

    p3b_path = drive_root / "track_b" / "phase3b_calibrated" / "P3B_cal_stos_256crops_ema_antibleed" / "best.pt"
    if p3b_path.exists():
        ms, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        ck = torch.load(p3b_path, map_location="cpu", weights_only=False)
        ms.load_state_dict(ck["stos_state"], strict=True)
        _, rv = evaluate_stos_with_tta(ms, sm, locked_val, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        _, rb = evaluate_stos_with_tta(ms, sm, locked_bleed, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
        member_val["p3b_cal_fs4"] = rv["logits"]
        member_bleed["p3b_cal_fs4"] = rb["logits"]
        del ms
        torch.cuda.empty_cache()

    print("\n=== PHASE 5A EXTENDED CROSS-ARCHITECTURE PLINIUS-3D ENSEMBLE (LOCKED UNSEEN SCROLLS, 8x TTA) ===")
    combos: list[tuple[str, dict[str, float]]] = [
        ("Plinius-DINO-v2 (808 crops, Two-Faced alone)", {"dino_v2_808": 1.0}),
        ("Trio 30/30/40 (v2_fs2 + P3B + DINO-v2)", {"plinius_v2_fs2": 0.30, "p3b_cal_fs4": 0.30, "dino_v2_808": 0.40}),
        ("Trio 25/25/50 (v2_fs2 + P3B + DINO-v2)", {"plinius_v2_fs2": 0.25, "p3b_cal_fs4": 0.25, "dino_v2_808": 0.50}),
        ("Trio 20/20/60 (v2_fs2 + P3B + DINO-v2)", {"plinius_v2_fs2": 0.20, "p3b_cal_fs4": 0.20, "dino_v2_808": 0.60}),
        ("Duo 40/60 (P3B + DINO-v2)", {"p3b_cal_fs4": 0.40, "dino_v2_808": 0.60}),
        ("Duo 40/60 (v2_fs2 + DINO-v2)", {"plinius_v2_fs2": 0.40, "dino_v2_808": 0.60}),
    ]
    for extra_k in [k for k in member_val if k.startswith("probe_")]:
        combos.append((
            f"Quad 20/20/45/15 (v2 + P3B + DINO-v2 + {extra_k})",
            {"plinius_v2_fs2": 0.20, "p3b_cal_fs4": 0.20, "dino_v2_808": 0.45, extra_k: 0.15},
        ))

    ens_results: dict[str, Any] = {}
    best_name, best_ap = "", -1.0
    ref_v, ref_b = full_v2["raw_val_8x"], full_v2["raw_bleed_8x"]
    for label, weights in combos:
        if not all(k in member_val for k in weights):
            continue
        lg_v = sum(w * member_val[k] for k, w in weights.items())
        lg_b = sum(w * member_bleed[k] for k, w in weights.items())
        mv = _eval_logits(lg_v, ref_v["y"], ref_v["cls"], ref_v["scroll"])
        mb = _eval_logits(lg_b, ref_b["y"], ref_b["cls"], ref_b["scroll"])
        br = (mb.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        ens_results[label] = {"weights": weights, "val": mv, "val_bleed": mb}
        print(
            f"  {label:56s} | AP={mv['equal_parent_ap']:.4f} | AUC={mv['equal_parent_auc']:.4f} | "
            f"FPR={mv['no_ink_fpr_at_05']:.4f} | FPR@80R={mv.get('fpr_at_80_recall')} | bleed={br}"
        )
        if float(mv["equal_parent_ap"] or 0.0) > best_ap:
            best_ap = float(mv["equal_parent_ap"] or 0.0)
            best_name = label

    print(f"\n>>> BEST PHASE 5A ENSEMBLE: {best_name} | AP={best_ap:.4f} | total_elapsed={time.time()-t0:.1f}s")

    clean_probes = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("val_logits", "bleed_logits")}
        for k, v in extra_probes.items()
    }
    summary = {
        "total_elapsed_s": round(time.time() - t0, 1),
        "extra_backbone_probes": clean_probes,
        "loso_giant_scrolls": loso_summary,
        "full_808_dino_v2": {
            "best_step": full_v2["best_step"],
            "best_ckpt_path": full_v2["best_ckpt_path"],
            "val_8x": full_v2["val_8x"],
            "bleed_8x": full_v2["bleed_8x"],
        },
        "best_ensemble_name": best_name,
        "best_ensemble_ap": best_ap,
        "ensemble_results": ens_results,
    }
    sp = out_dir / "PHASE5A_SCALE_LOSO_SUMMARY.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {sp}")


if __name__ == "__main__":
    main()
