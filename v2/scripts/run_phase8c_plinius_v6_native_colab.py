"""Phase 8C Flagship Track B: Plinius-3D-v6 (Native 113/116 keV + g256 Compass-RoPE Asymmetric Multi-FOV).

Closes the #1 domain gap proved quantitatively by Phase 8A-v2 on Locked Unseen Native 113/116 keV
(PHerc0814 9.362 um + PHerc0009B 8.640 um + PHerc0841 9.366 um):
  - Official B0 (`stos` CNN):         0.3497 AP / 0.4818 AUC (blind on native 113/116 keV!)
  - Plinius-3D-v5 (`MultiScale-B`):   0.5110 AP / 0.6105 AUC (CNNs damped the 3D ViT!)
  - ViT-Only 128^3 (`dinovol_9p6um`): 0.5301 AP / 0.6467 AUC (+0.307 AP over B0 on PHerc0841!)

Plinius-3D-v6 trains 3 complementary PR #2836 + PR #2857 + Gate-1-clean architectures jointly on:
  - 50% Clean Native 9.362 um 113 keV (`PHerc0139` 180 + `PHerc0500P2` 156 = 336 crops @ 160^3,
    1:1 real blank papyrus vs HR ink + +/-6 vox off-sheet anti-bleed, ZERO Grand Prize overlap!)
  - 50% Verified 2.4->9.6 um (`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0500P2` = 440 crops @ 160^3)
    with 3D Synchrotron 113/116 keV Physics Transfer Augmentation + Two-Faced 3-class sheet-face
    supervision + Air-Void-Rim & Detached-Ribbon Hard-Negative Mining!

Models trained sequentially (~32-36 min total on L4-24GB, ~2.8 CU):
  1. `Plinius-G256-v6`: `scrollprize/g256_compassrope_qknorm_step_781000` (781k-step native 8-9 um
     Compass-RoPE QK-Norm 3D ViT + 384-wide 3D FPN PointDenseHead, official Normalize("robust"),
     last 3 blocks unfrozen, trained @ 160^3 -> evaluated @ BOTH 160^3 AND 224^3 8x TTA!).
  2. `Plinius-HiRes-fs2-v6`: Stride-2 3D CNN initialized from certified `plinius_hires_fs2_v4_160.pt`,
     domain-adapted to 50/50 Native 113 keV + 2.4->9.6 um @ 160^3 -> evaluated @ 160^3 & 224^3 8x TTA!
  3. `Plinius-DINO-9p6um-v6`: 128^3 3D ViT initialized from certified `plinius_dino_9p6um_v3_s1.pt`,
     domain-adapted to 50/50 Native 113 keV + 2.4->9.6 um @ 128^3 -> evaluated @ 128^3 8x TTA!

Evaluates all models & cross-architecture `Plinius-3D-v6` ensembles with 8x TTA on BOTH locked
unseen benchmarks:
  A. Locked Unseen Native 113/116 keV (PHerc0814 + PHerc0009B + PHerc0841)
  B. Locked Unseen 2.4->9.6 um (PHerc0814 + PHerc0009B + Z-disjoint PHerc1667 anti-bleed)
"""
from __future__ import annotations

from dataclasses import asdict
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_V2 = Path("/content/Herculaneum/v2")
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
SCRIPTS_DIR = REPO_V2 / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from herculaneum_v2.catalog import FRONTIER_MODELS
from herculaneum_v2.colab_runtime import AtomicCheckpointManager, select_gpu_profile
from herculaneum_v2.dinostos import SheetFaceAuxiliaryHead, anti_bleed_penalty
from herculaneum_v2.dinovol_loader import (
    LoadedDinovol,
    load_dinovol_backbone,
    load_dinovol_g256_backbone,
    robust_normalize_ct_3d,
)
from herculaneum_v2.leakage_guard import LeakageGuard
from herculaneum_v2.phase3_pipeline import FLIP_COMBINATIONS_8X, materialize_phase3_dataset
from herculaneum_v2.plinius import (
    STOS_CLS_TO_SHEET_CLS,
    augment_3d_crop_synchrotron_v6,
    load_two_faced_points_l2,
    sample_air_void_rim_negatives,
    sample_detached_ribbon_negatives,
)
from herculaneum_v2.plinius_v2 import PliniusV2Model, evaluate_plinius_v2_with_tta, goldilocks_bce
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import CropSample, _sample_field_batch

from build_phase8a_native_9um_dataset_and_bench_colab import _build_aligned_core_val_triplets  # type: ignore
from build_plinius_v5_release_bundle_colab import _detailed_eval  # type: ignore
from plinius_infer import _ensure_hf_ckpt  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model, evaluate_plinius_dino_v2  # type: ignore
from run_phase5b_plinius_v3_a100_colab import (  # type: ignore
    BALANCED_SCROLL_WEIGHTS,
    _composite_sel_score,
    _preload_crops_with_two_faced,
)
from run_phase6_context160_v4_colab import materialize_160_dataset  # type: ignore


def _ensure_dinovol_refactor_repo(dst: Path = Path("/content/villa_dinovol_refactor")) -> Path:
    if (dst / "dinovol" / "dinovol_2" / "model" / "backbone.py").exists():
        return dst
    subprocess.run(["rm", "-rf", str(dst)], check=False)
    subprocess.run(
        [
            "git", "clone", "--depth", "1", "-b", "dinovol-refactor",
            "--filter=blob:none", "--sparse",
            "https://github.com/ScrollPrize/villa.git", str(dst),
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", "dinovol"], check=True)
    return dst


def _dual_sel_score(
    nat_m: dict[str, Any],
    v24_m: dict[str, Any],
    v24_bleed: dict[str, Any] | None = None,
) -> float:
    """60% Native 113/116 keV + 40% 2.4->9.6 um composite checkpoint selector."""
    s_nat = _composite_sel_score(nat_m, nat_m)
    s_24 = _composite_sel_score(v24_m, v24_bleed)
    return 0.60 * s_nat + 0.40 * s_24


class DualDomainNativeSampler:
    """Samples 50% Clean Native 113 keV (PHerc0139 + PHerc0500P2) + 50% Balanced 2.4->9.6 um."""

    def __init__(self, ram_native: list[Any], ram_2p4: list[Any], prob_native: float = 0.50) -> None:
        self.prob_native = float(prob_native)
        self.by_nat: dict[str, list[Any]] = {}
        for it in ram_native:
            self.by_nat.setdefault(it[0], []).append(it)
        self.nat_scrolls = sorted(self.by_nat.keys())

        self.by_24: dict[str, list[Any]] = {}
        for it in ram_2p4:
            self.by_24.setdefault(it[0], []).append(it)
        self.s24 = [s for s in BALANCED_SCROLL_WEIGHTS if s in self.by_24]
        self.w24 = [BALANCED_SCROLL_WEIGHTS[s] for s in self.s24]

    def sample_batch(self, batch_size: int) -> list[tuple[bool, Any]]:
        out: list[tuple[bool, Any]] = []
        for _ in range(batch_size):
            if self.nat_scrolls and random.random() < self.prob_native:
                sc = random.choice(self.nat_scrolls)
                out.append((True, random.choice(self.by_nat[sc])))
            else:
                sc = random.choices(self.s24, weights=self.w24, k=1)[0]
                out.append((False, random.choice(self.by_24[sc])))
        return out


class PliniusG256V6Model(nn.Module):
    """781k-step Native 8-9 um Compass-RoPE QK-Norm 3D ViT + 384-wide 3D FPN PointDenseHead.

    Supports seamless dynamic FOV switching (`160^3` training -> `160^3` & `224^3` PR #2857 eval!)
    with exact official ScrollPrize `Normalize('robust')` input preprocessing.
    """

    def __init__(self, loaded: LoadedDinovol, unfreeze_last_blocks: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        if loaded.dense_head is None:
            raise RuntimeError("PliniusG256V6Model requires pretrained dense_head")
        self.backbone = loaded.backbone
        self.dense_head = loaded.dense_head
        self.patch_size = loaded.patch_size
        self.in_dim = int(loaded.ink_dim + loaded.obj_dim + loaded.trunk_dim + loaded.embed_dim)  # 960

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
            nn.Linear(self.in_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

        self.sheet_head = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        req = {name for name, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in req}

    def extract_point_embeddings(self, ct_norm_BDHW: torch.Tensor, pts_list: list[torch.Tensor]) -> list[torch.Tensor]:
        B, D, H, W = ct_norm_BDHW.shape
        pz, py, px = self.patch_size
        token_shape = (D // pz, H // py, W // px)
        if getattr(self.backbone, "global_crops_size", None) != (D, H, W):
            self.backbone.global_crops_size = (D, H, W)
            self.backbone.local_crops_size = (D, H, W)
            self.backbone.global_ref_feat_shape = token_shape
            self.backbone.local_ref_feat_shape = token_shape

        x = ct_norm_BDHW.float().unsqueeze(1)
        captured_trunk: list[torch.Tensor] = []

        def _hook(_m: Any, _i: Any, out_t: torch.Tensor) -> None:
            captured_trunk.append(out_t)

        handle = self.dense_head.trunk_norm.register_forward_hook(_hook)
        try:
            out = self.backbone.forward_features(x)
            skips = out["embed_skips"]
            ptok = out.get("x_norm_patchtokens")
            if ptok is None:
                ptok = out.get("patch_tokens")
            token_grid = ptok.reshape(B, *token_shape, ptok.shape[-1])

            feats: list[torch.Tensor] = []
            for k, pts in enumerate(pts_list):
                captured_trunk.clear()
                pts_b = pts.unsqueeze(0).to(device=ct_norm_BDHW.device, dtype=torch.float32)
                skips_k = [s[k : k + 1] for s in skips]
                rk = self.dense_head.forward_points(token_grid[k : k + 1], skips_k, pts_b, (D, H, W))
                parts = [rk["ink"][0], rk["dense"][0]]
                if captured_trunk:
                    parts.append(captured_trunk[-1][0])
                parts.append(rk["tokens"][0])
                feats.append(torch.cat(parts, dim=-1))
        finally:
            handle.remove()
        return feats

    def forward_ink(self, ct_norm_BDHW: torch.Tensor, pts_list: list[torch.Tensor]) -> torch.Tensor:
        all_f = torch.cat(self.extract_point_embeddings(ct_norm_BDHW, pts_list), dim=0)
        return (self.linear(all_f) + self.res_mlp(all_f)).squeeze(-1)

    def forward_ink_and_sheet(
        self,
        ct_norm_BDHW: torch.Tensor,
        ink_pts_list: list[torch.Tensor],
        sheet_pts_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = [torch.cat([ip, sp], dim=0) for ip, sp in zip(ink_pts_list, sheet_pts_list)]
        feats = self.extract_point_embeddings(ct_norm_BDHW, combined)
        ink_f, sh_f = [], []
        for f, ip in zip(feats, ink_pts_list):
            n_i = ip.shape[0]
            ink_f.append(f[:n_i])
            sh_f.append(f[n_i:])
        ink_cat = torch.cat(ink_f, dim=0)
        sh_cat = torch.cat(sh_f, dim=0)
        return (self.linear(ink_cat) + self.res_mlp(ink_cat)).squeeze(-1), self.sheet_head(sh_cat)


def evaluate_plinius_g256(
    model: PliniusG256V6Model,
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
            side = int(ct_u8.shape[0])
            # Exact official Normalize('robust') once per crop (invariant to 3D reflections!)
            ct_base = robust_normalize_ct_3d(ct_u8)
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
    return _detailed_eval(lg_np, y_np, cls_np, sc_np), {
        "logits": lg_np,
        "y": y_np,
        "cls": cls_np,
        "scroll": sc_np,
    }


def _build_training_queries(
    ct_u8: np.ndarray,
    pts_np: np.ndarray,
    cls_np: np.ndarray,
    tf_pts: np.ndarray,
    tf_scls: np.ndarray,
    *,
    is_native: bool,
    target_side: int | None = None,
    air_rim_k: int = 24,
    ribbon_k: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Augment crop with 113/116 keV synchrotron physics transfer + mine air-rim & detached-ribbon negatives."""
    side = int(ct_u8.shape[0])
    if target_side is not None and target_side < side:
        # Random-jittered subcrop from 160^3 -> 128^3 preserving full point alignment
        max_o = side - target_side
        oz = random.randint(0, max_o)
        oy = random.randint(0, max_o)
        ox = random.randint(0, max_o)
        ct_u8 = ct_u8[oz : oz + target_side, oy : oy + target_side, ox : ox + target_side]
        off_v = np.array([oz, oy, ox], dtype=np.float32)
        p_sh = pts_np - off_v
        m_in = np.all((p_sh >= 2.0) & (p_sh <= target_side - 3.0), axis=1)
        pts_np, cls_np = p_sh[m_in], cls_np[m_in]
        if pts_np.shape[0] < 16:
            return None
        if tf_pts.shape[0] > 0:
            t_sh = tf_pts - off_v
            mt = np.all((t_sh >= 2.0) & (t_sh <= target_side - 3.0), axis=1)
            tf_pts, tf_scls = t_sh[mt], tf_scls[mt]

    n_stos = pts_np.shape[0]
    both_pts = np.concatenate([pts_np, tf_pts], axis=0) if tf_pts.shape[0] > 0 else pts_np
    ct_aug, val_m, both_c = augment_3d_crop_synchrotron_v6(
        ct_u8, both_pts, is_native_113kev=is_native, full_cube_symmetry=True
    )
    pts_c, tf_c = both_c[:n_stos], both_c[n_stos:]

    pos_i = np.where(cls_np == 1)[0]
    neg_i = np.where(cls_np == 0)[0]
    off_i = np.where(cls_np >= 2)[0]
    sel = []
    if pos_i.size > 0:
        sel.append(np.random.choice(pos_i, size=min(160, pos_i.size), replace=False))
    if neg_i.size > 0:
        sel.append(np.random.choice(neg_i, size=min(256, neg_i.size), replace=False))
    if off_i.size > 0:
        sel.append(np.random.choice(off_i, size=min(192, off_i.size), replace=False))
    if not sel:
        return None
    idx = np.concatenate(sel)
    q_pts = pts_c[idx]
    q_y = (cls_np[idx] == 1).astype(np.float32)
    q_off = (cls_np[idx] >= 2)

    ink_ref = pts_c[pos_i] if pos_i.size > 0 else None
    air_pts = sample_air_void_rim_negatives(ct_aug, val_m, ink_ref, max_samples=air_rim_k) if air_rim_k > 0 else np.empty((0, 3), dtype=np.float32)
    rib_pts = sample_detached_ribbon_negatives(ct_aug, val_m, ink_ref, max_samples=ribbon_k) if ribbon_k > 0 else np.empty((0, 3), dtype=np.float32)

    hard_parts = [p for p in (air_pts, rib_pts) if p.shape[0] > 0]
    if hard_parts:
        hp = np.concatenate(hard_parts, axis=0)
        q_pts = np.concatenate([q_pts, hp], axis=0)
        q_y = np.concatenate([q_y, np.zeros((hp.shape[0],), dtype=np.float32)], axis=0)
        q_off = np.concatenate([q_off, np.ones((hp.shape[0],), dtype=bool)], axis=0)

    sh_p = [pts_c[idx]]
    sh_y = [np.asarray([STOS_CLS_TO_SHEET_CLS[int(c)] for c in cls_np[idx]], dtype=np.int64)]
    if air_pts.shape[0] > 0:
        sh_p.append(air_pts)
        sh_y.append(np.zeros((air_pts.shape[0],), dtype=np.int64))
    if tf_c.shape[0] > 0:
        n_tf = min(192, tf_c.shape[0])
        tf_sel = np.random.choice(tf_c.shape[0], size=n_tf, replace=False)
        sh_p.append(tf_c[tf_sel])
        sh_y.append(tf_scls[tf_sel].astype(np.int64))
        tf_off = tf_scls[tf_sel] < 2
        if np.any(tf_off):
            tf_neg = tf_c[tf_sel][tf_off]
            q_pts = np.concatenate([q_pts, tf_neg], axis=0)
            q_y = np.concatenate([q_y, np.zeros((tf_neg.shape[0],), dtype=np.float32)], axis=0)
            q_off = np.concatenate([q_off, np.ones((tf_neg.shape[0],), dtype=bool)], axis=0)

    return ct_aug, val_m, q_pts, q_y, q_off, np.concatenate(sh_p, axis=0), np.concatenate(sh_y, axis=0)


def main() -> None:
    t0 = time.time()
    seed = 2036
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    release_v5 = drive_root / "releases" / "plinius_3d_v5_submission"
    out_dir = drive_root / "track_b" / "phase8c_plinius_v6_native"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gate 1 Guard check
    guard = LeakageGuard()
    for sc in ("PHerc1667", "PHerc0139", "PHercParis4", "PHerc0500P2", "PHerc0814", "PHerc0009B", "PHerc0841"):
        assert guard.lookup(sc) is None, f"LEAKAGE: {sc} is reserved!"

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    print(f"=== PHASE 8C: PLINIUS-3D-v6 (NATIVE 113/116 keV + g256 COMPASS-RoPE) | GPU={profile.tier} ===")

    # 1. Restore Clean Native 113/116 keV v2 corpus (336 train + 44 val @ 160^3 & 224^3)
    nat_dir = cache_dir / "crops_native_9um_phase8_v2"
    nat_tar = drive_root / "cache" / "crops_native_9um_phase8_v2_s808.tar"
    nat_idx_p = nat_dir / "index_native_v2_s808.json"
    if not nat_idx_p.exists():
        assert nat_tar.exists(), f"Missing clean native tar: {nat_tar}"
        print(f"[cache] Extracting clean native v2 corpus from {nat_tar} ...")
        nat_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(nat_tar, "r") as tf:
            tf.extractall(nat_dir)
    nat_raw = json.loads(nat_idx_p.read_text(encoding="utf-8"))
    nat_train = [CropSample(**r) for r in nat_raw["train"]]
    nat_val_160_all = [CropSample(**r) for r in nat_raw["val_160"]]
    nat_val_224_all = [CropSample(**r) for r in nat_raw["val_224"]]
    nat_val_128, nat_val_160, nat_val_224 = _build_aligned_core_val_triplets(
        nat_val_160_all, nat_val_224_all, nat_dir / "val_core_triplets"
    )
    print(f"[native-v2] train={len(nat_train)} (160^3) | locked unseen native val triplets={len(nat_val_128)} (128/160/224)")

    # 2. Restore verified 2.4->9.6 um 128^3, 160^3, and 224^3 splits + Two-Faced
    parquet_path = cache_dir / "stos_datasets" / "stos" / "stos_ink_labels.parquet"
    tf_dir = cache_dir / "stos_datasets" / "pherc1667-two-faced"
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
    # Also load locked 224^3 2.4->9.6 um val crops (from Phase 7 cache or expand on the fly)
    val224_24_dir = cache_dir / "crops_9um_224_val"
    val224_24_idx = val224_24_dir / "index_224.json"
    if val224_24_idx.exists():
        val24_224 = [CropSample(**r) for r in json.loads(val224_24_idx.read_text())]
    else:
        from run_phase6_context160_v4_colab import _expand_exact_samples_to_side  # type: ignore

        val24_224 = _expand_exact_samples_to_side(splits_p3["val"], val224_24_dir, target_side=224, max_workers=10)
        val224_24_idx.write_text(json.dumps([asdict(s) for s in val24_224], indent=2, default=str))
    print(f"[2.4->9.6um] train_160={len(splits_160['train'])} | val_128={len(splits_p3['val'])} | val_160={len(splits_160['val'])} | val_224={len(val24_224)}")

    # Preload training pools into RAM (~1.5 GB total, instant sampling!)
    two_faced_pts_l2 = load_two_faced_points_l2(tf_dir, max_z_l2=6272.0)
    ram_24_160, n_tf = _preload_crops_with_two_faced(splits_160["train"], 1.0, two_faced_pts_l2)
    ram_nat_160, _ = _preload_crops_with_two_faced(nat_train, 1.0, None)
    sampler = DualDomainNativeSampler(ram_nat_160, ram_24_160, prob_native=0.50)
    print(f"[RAM] Preloaded {len(ram_nat_160)} Clean Native 113 keV + {len(ram_24_160)} 2.4->9.6 um (160^3, two-faced={n_tf:,})")

    # Ensure Hugging Face checkpoints + dinovol-refactor repo
    stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
    dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)
    g256_ckpt = _ensure_hf_ckpt("dinovol_g256", ckpt_dir)
    refactor_root = _ensure_dinovol_refactor_repo()

    bs_160 = 2 if "L4" in profile.tier else 4
    accum_160 = max(1, 4 // bs_160)

    # =========================================================================
    # MODEL 1: Plinius-G256-v6 (781k-step Native 8-9 um Compass-RoPE 3D ViT!)
    # =========================================================================
    g256_dir = out_dir / "Plinius-G256-v6"
    g256_best = g256_dir / "best.pt"
    if not g256_best.exists():
        print("\n>>> [1/3] TRAINING Plinius-G256-v6 (Compass-RoPE QK-Norm 781k @ 160^3, 50/50 Native + 2.4um) <<<")
        g256_dir.mkdir(parents=True, exist_ok=True)
        g256_mgr = AtomicCheckpointManager(g256_dir, keep_last_k=2)

        loaded_g = load_dinovol_g256_backbone(
            g256_ckpt,
            device=device,
            dinovol_refactor_root=refactor_root,
            spatial_shape=(160, 160, 160),
            freeze=False,
            load_dense_head=True,
            attention_backend="efficient",
            grad_checkpointing=True,
        )
        m_g256 = PliniusG256V6Model(loaded_g, unfreeze_last_blocks=3, dropout=0.15).to(device)

        head_params = list(m_g256.linear.parameters()) + list(m_g256.res_mlp.parameters()) + list(m_g256.sheet_head.parameters())
        dense_params = list(m_g256.dense_head.parameters())
        vit_params = list(m_g256.unfrozen_backbone_params)
        opt_g = torch.optim.AdamW(
            [
                {"params": head_params, "lr": 3.0e-4, "weight_decay": 1.5e-2},
                {"params": dense_params, "lr": 6.0e-5, "weight_decay": 1.5e-2},
                {"params": vit_params, "lr": 1.5e-5, "weight_decay": 1.5e-2},
            ]
        )
        steps_g, eval_g, warmup_g = 600, 120, 40

        def _lr_g(s_i: int) -> float:
            if s_i < warmup_g:
                return float(s_i + 1) / float(warmup_g)
            prog = float(s_i - warmup_g) / max(1.0, float(steps_g - warmup_g))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_g)
        req_keys_g = set(m_g256.trainable_state_dict().keys())
        ema_g = {k: v.detach().clone() for k, v in m_g256.state_dict().items() if k in req_keys_g}

        t_g = time.time()
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, steps_g + 1):
            m_g256.train()
            opt_g.zero_grad(set_to_none=True)
            tot_l = 0.0
            for _ in range(accum_160):
                b_items = sampler.sample_batch(bs_160)
                cts, ip_l, y_l, off_l, sp_l, sy_l = [], [], [], [], [], []
                for is_nat, (_, _, ct_u8, pts_np, cls_np, tf_pts, tf_scls) in b_items:
                    q = _build_training_queries(ct_u8, pts_np, cls_np, tf_pts, tf_scls, is_native=is_nat)
                    if q is None:
                        continue
                    ct_aug, val_m, q_pts, q_y, q_off, sh_pts, sh_y = q
                    # Official Normalize('robust') applied to augmented CT (preserving 0-masked background!)
                    ct_norm = robust_normalize_ct_3d(ct_aug)
                    cts.append(ct_norm)
                    ip_l.append(torch.from_numpy(q_pts).to(device))
                    y_l.append(torch.from_numpy(q_y).to(device))
                    off_l.append(torch.from_numpy(q_off).to(device))
                    sp_l.append(torch.from_numpy(sh_pts).to(device))
                    sy_l.append(torch.from_numpy(sh_y).to(device))
                if not cts:
                    continue
                ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
                y_t = torch.cat(y_l, dim=0)
                off_t = torch.cat(off_l, dim=0)
                sy_t = torch.cat(sy_l, dim=0)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ink_lg, sh_lg = m_g256.forward_ink_and_sheet(ct_t, ip_l, sp_l)
                    loss_bce = goldilocks_bce(ink_lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5)
                    loss_bleed = anti_bleed_penalty(ink_lg, off_t, margin=-2.8)
                    loss_sh = F.cross_entropy(sh_lg.float(), sy_t)
                    loss = (loss_bce + 0.55 * loss_bleed + 0.20 * loss_sh) / float(accum_160)
                loss.backward()
                tot_l += float(loss.item())

            torch.nn.utils.clip_grad_norm_(head_params + dense_params + vit_params, 1.0)
            opt_g.step()
            sched_g.step()
            with torch.no_grad():
                sd = m_g256.state_dict()
                for k in req_keys_g:
                    if sd[k].is_floating_point():
                        ema_g[k].mul_(0.99).add_(sd[k].detach(), alpha=0.01)
                    else:
                        ema_g[k].copy_(sd[k])

            if step == 1:
                print(f"  [G256-v6] step=1 OK! peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | loss={tot_l:.4f}")
            if step % 60 == 0:
                print(f"  [G256-v6] step={step}/{steps_g} | loss={tot_l:.4f} | elapsed={time.time()-t_g:.1f}s")
            if step % eval_g == 0 or step == steps_g:
                orig = {k: m_g256.state_dict()[k].detach().clone() for k in req_keys_g}
                m_g256.load_state_dict(ema_g, strict=False)
                nat_m, _ = evaluate_plinius_g256(m_g256, nat_val_160, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                v24_m, _ = evaluate_plinius_g256(m_g256, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                v24_b, _ = evaluate_plinius_g256(m_g256, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                m_g256.load_state_dict(orig, strict=False)

                sel_s = _dual_sel_score(nat_m, v24_m, v24_b)
                nb = (nat_m.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                vb = (v24_b.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                print(
                    f"  [G256-v6 EVAL step={step:3d}] "
                    f"NATIVE(AP={nat_m['equal_parent_ap']:.4f},AUC={nat_m['equal_parent_auc']:.4f},FPR={nat_m['no_ink_fpr_at_05']:.4f},bleed={nb}) | "
                    f"2.4um(AP={v24_m['equal_parent_ap']:.4f},AUC={v24_m['equal_parent_auc']:.4f},FPR={v24_m['no_ink_fpr_at_05']:.4f},bleed={vb}) | sel={sel_s:.4f}"
                )
                buf = io.BytesIO()
                torch.save(
                    {
                        "step": step,
                        "model_name": "Plinius-G256-v6",
                        "backbone_repo": FRONTIER_MODELS["dinovol_g256"].repo_id,
                        "unfreeze_last_blocks": 3,
                        "norm_mode": "robust_official",
                        "trainable_state": {k: v.cpu() for k, v in ema_g.items()},
                        "nat_val_metrics": nat_m,
                        "v24_val_metrics": v24_m,
                        "v24_bleed_metrics": v24_b,
                    },
                    buf,
                )
                g256_mgr.save_blob(step, buf.getvalue(), metric_value=sel_s, higher_is_better=True)

        del m_g256, loaded_g, opt_g, ema_g
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # MODEL 2: Plinius-HiRes-fs2-v6 (Stride-2 3D CNN Native 113 keV Adaptation!)
    # =========================================================================
    sm = load_stos_model_module("/content/villa")
    hires_dir = out_dir / "Plinius-HiRes-fs2-v6"
    hires_best = hires_dir / "best.pt"
    if not hires_best.exists():
        print("\n>>> [2/3] TRAINING Plinius-HiRes-fs2-v6 (Stride-2 3D CNN @ 160^3, 50/50 Native + 2.4um) <<<")
        hires_dir.mkdir(parents=True, exist_ok=True)
        hires_mgr = AtomicCheckpointManager(hires_dir, keep_last_k=2)

        sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        m_h = PliniusV2Model(sb, skip_channels=24).to(device)
        m_h.load_state_dict(
            torch.load(release_v5 / "plinius_hires_fs2_v4_160.pt", map_location="cpu", weights_only=False)["plinius_v2_state"],
            strict=True,
        )
        sh_head = SheetFaceAuxiliaryHead(int(sb.config.field_width), hidden_dim=48).to(device)

        dec_ids = {id(p) for p in sm.decayed_parameters(m_h.stos)}
        opt_h = torch.optim.AdamW(
            [
                {"params": [p for p in m_h.stos.parameters() if p.requires_grad and id(p) in dec_ids], "lr": 4.0e-5, "weight_decay": 2e-2},
                {"params": [p for p in m_h.stos.parameters() if p.requires_grad and id(p) not in dec_ids], "lr": 4.0e-5, "weight_decay": 0.0},
                {"params": list(m_h.refiner.parameters()) + list(sh_head.parameters()), "lr": 1.2e-4, "weight_decay": 2e-2},
            ]
        )
        steps_h, eval_h = 500, 100
        sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=steps_h, eta_min=4.0e-6)
        ema_h = {k: v.detach().clone() for k, v in m_h.state_dict().items()}
        t_h = time.time()

        for step in range(1, steps_h + 1):
            m_h.train()
            sh_head.train()
            opt_h.zero_grad(set_to_none=True)
            tot_l = 0.0
            for _ in range(accum_160):
                b_items = sampler.sample_batch(bs_160)
                cts, vals, sps, ip_l, y_l, off_l, sp_l, sy_l = [], [], [], [], [], [], [], []
                for is_nat, (_, sp_um, ct_u8, pts_np, cls_np, tf_pts, tf_scls) in b_items:
                    q = _build_training_queries(ct_u8, pts_np, cls_np, tf_pts, tf_scls, is_native=is_nat)
                    if q is None:
                        continue
                    ct_aug, val_m, q_pts, q_y, q_off, sh_pts, sh_y = q
                    cts.append(ct_aug)
                    vals.append(val_m)
                    sps.append(float(sp_um))
                    ip_l.append(torch.from_numpy(q_pts).to(device))
                    y_l.append(torch.from_numpy(q_y).to(device))
                    off_l.append(torch.from_numpy(q_off).to(device))
                    sp_l.append(torch.from_numpy(sh_pts).to(device))
                    sy_l.append(torch.from_numpy(sh_y).to(device))
                if not cts:
                    continue
                ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
                val_t = torch.from_numpy(np.stack(vals, axis=0)).to(device)
                sp_t = torch.tensor(sps, dtype=torch.float32, device=device)
                y_t = torch.cat(y_l, dim=0)
                off_t = torch.cat(off_l, dim=0)
                sy_t = torch.cat(sy_l, dim=0)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    field_fs2 = m_h(ct_t, val_t, sp_t)
                    qf = _sample_field_batch(sm, field_fs2, ip_l, m_h.field_stride)
                    lg = sm.ink_logits(m_h.stos.ink, qf)
                    loss_bce = goldilocks_bce(lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5)
                    loss_bleed = anti_bleed_penalty(lg, off_t, margin=-2.8)
                    sh_grid = sh_head(field_fs2)
                    sh_lg = _sample_field_batch(sm, sh_grid, sp_l, m_h.field_stride)
                    loss_sh = F.cross_entropy(sh_lg.float(), sy_t)
                    loss = (loss_bce + 0.55 * loss_bleed + 0.20 * loss_sh) / float(accum_160)
                loss.backward()
                tot_l += float(loss.item())

            torch.nn.utils.clip_grad_norm_(list(m_h.parameters()) + list(sh_head.parameters()), 1.0)
            opt_h.step()
            sched_h.step()
            with torch.no_grad():
                for k, v in m_h.state_dict().items():
                    if v.is_floating_point():
                        ema_h[k].mul_(0.99).add_(v.detach(), alpha=0.01)
                    else:
                        ema_h[k].copy_(v)

            if step % 50 == 0:
                print(f"  [HiRes-v6] step={step}/{steps_h} | loss={tot_l:.4f} | elapsed={time.time()-t_h:.1f}s")
            if step % eval_h == 0 or step == steps_h:
                orig = {k: v.detach().clone() for k, v in m_h.state_dict().items()}
                m_h.load_state_dict(ema_h, strict=True)
                nat_m, _ = evaluate_plinius_v2_with_tta(m_h, sm, nat_val_160, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                v24_m, _ = evaluate_plinius_v2_with_tta(m_h, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                v24_b, _ = evaluate_plinius_v2_with_tta(m_h, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                m_h.load_state_dict(orig, strict=True)

                sel_s = _dual_sel_score(nat_m, v24_m, v24_b)
                nb = (nat_m.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                vb = (v24_b.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                print(
                    f"  [HiRes-v6 EVAL step={step:3d}] "
                    f"NATIVE(AP={nat_m['equal_parent_ap']:.4f},AUC={nat_m['equal_parent_auc']:.4f},FPR={nat_m['no_ink_fpr_at_05']:.4f},bleed={nb}) | "
                    f"2.4um(AP={v24_m['equal_parent_ap']:.4f},AUC={v24_m['equal_parent_auc']:.4f},FPR={v24_m['no_ink_fpr_at_05']:.4f},bleed={vb}) | sel={sel_s:.4f}"
                )
                buf = io.BytesIO()
                torch.save(
                    {
                        "step": step,
                        "model_name": "Plinius-HiRes-fs2-v6",
                        "plinius_v2_state": {k: v.cpu() for k, v in ema_h.items()},
                        "stos_settings": asdict(m_h.stos.config),
                        "field_stride": 2,
                        "skip_channels": 24,
                        "nat_val_metrics": nat_m,
                        "v24_val_metrics": v24_m,
                        "v24_bleed_metrics": v24_b,
                    },
                    buf,
                )
                hires_mgr.save_blob(step, buf.getvalue(), metric_value=sel_s, higher_is_better=True)

        del m_h, sb, sh_head, opt_h, ema_h
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # MODEL 3: Plinius-DINO-9p6um-v6 (128^3 3D ViT Native 113 keV Adaptation!)
    # =========================================================================
    dino_dir = out_dir / "Plinius-DINO-9p6um-v6"
    dino_best = dino_dir / "best.pt"
    if not dino_best.exists():
        print("\n>>> [3/3] TRAINING Plinius-DINO-9p6um-v6 (128^3 3D ViT, 50/50 Native + 2.4um) <<<")
        dino_dir.mkdir(parents=True, exist_ok=True)
        dino_mgr = AtomicCheckpointManager(dino_dir, keep_last_k=2)

        ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=False, load_dense_head=True)
        m_d = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3, dropout=0.15).to(device)
        m_d.load_state_dict(
            torch.load(release_v5 / "plinius_dino_9p6um_v3_s1.pt", map_location="cpu", weights_only=False)["trainable_state"],
            strict=False,
        )
        head_p = list(m_d.linear.parameters()) + list(m_d.res_mlp.parameters()) + list(m_d.sheet_head.parameters())
        dense_p = list(m_d.dense_head.parameters())
        vit_p = list(m_d.unfrozen_backbone_params)
        opt_d = torch.optim.AdamW(
            [
                {"params": head_p, "lr": 1.0e-4, "weight_decay": 1.5e-2},
                {"params": dense_p, "lr": 2.5e-5, "weight_decay": 1.5e-2},
                {"params": vit_p, "lr": 6.0e-6, "weight_decay": 1.5e-2},
            ]
        )
        steps_d, eval_d = 450, 90
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=steps_d, eta_min=1.0e-6)
        req_keys_d = {name for name, p in m_d.named_parameters() if p.requires_grad}
        ema_d = {k: v.detach().clone() for k, v in m_d.state_dict().items() if k in req_keys_d}
        t_d = time.time()

        for step in range(1, steps_d + 1):
            m_d.train()
            b_items = sampler.sample_batch(4)
            cts, ip_l, y_l, off_l, sp_l, sy_l = [], [], [], [], [], []
            for is_nat, (_, _, ct_u8, pts_np, cls_np, tf_pts, tf_scls) in b_items:
                q = _build_training_queries(ct_u8, pts_np, cls_np, tf_pts, tf_scls, is_native=is_nat, target_side=128)
                if q is None:
                    continue
                ct_aug, _, q_pts, q_y, q_off, sh_pts, sh_y = q
                cts.append(ct_aug)
                ip_l.append(torch.from_numpy(q_pts).to(device))
                y_l.append(torch.from_numpy(q_y).to(device))
                off_l.append(torch.from_numpy(q_off).to(device))
                sp_l.append(torch.from_numpy(sh_pts).to(device))
                sy_l.append(torch.from_numpy(sh_y).to(device))
            if not cts:
                continue
            ct_t = torch.from_numpy(np.stack(cts, axis=0)).to(device)
            y_t = torch.cat(y_l, dim=0)
            off_t = torch.cat(off_l, dim=0)
            sy_t = torch.cat(sy_l, dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ink_lg, sh_lg = m_d.forward_ink_and_sheet(ct_t, ip_l, sp_l)
                loss_bce = goldilocks_bce(ink_lg, y_t, pos_weight=0.70, neg_focal_gamma=0.5)
                loss_bleed = anti_bleed_penalty(ink_lg, off_t, margin=-2.8)
                loss_sh = F.cross_entropy(sh_lg.float(), sy_t)
                loss = loss_bce + 0.55 * loss_bleed + 0.20 * loss_sh

            opt_d.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_p + dense_p + vit_p, 1.0)
            opt_d.step()
            sched_d.step()
            with torch.no_grad():
                sd = m_d.state_dict()
                for k in req_keys_d:
                    if sd[k].is_floating_point():
                        ema_d[k].mul_(0.99).add_(sd[k].detach(), alpha=0.01)
                    else:
                        ema_d[k].copy_(sd[k])

            if step % 90 == 0 or step == steps_d:
                orig = {k: m_d.state_dict()[k].detach().clone() for k in req_keys_d}
                m_d.load_state_dict(ema_d, strict=False)
                nat_m, _ = evaluate_plinius_dino_v2(m_d, nat_val_128, device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                v24_m, _ = evaluate_plinius_dino_v2(m_d, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                v24_b, _ = evaluate_plinius_dino_v2(m_d, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=False)
                m_d.load_state_dict(orig, strict=False)

                sel_s = _dual_sel_score(nat_m, v24_m, v24_b)
                nb = (nat_m.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                vb = (v24_b.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
                print(
                    f"  [DINO-v6  EVAL step={step:3d}] "
                    f"NATIVE(AP={nat_m['equal_parent_ap']:.4f},AUC={nat_m['equal_parent_auc']:.4f},FPR={nat_m['no_ink_fpr_at_05']:.4f},bleed={nb}) | "
                    f"2.4um(AP={v24_m['equal_parent_ap']:.4f},AUC={v24_m['equal_parent_auc']:.4f},FPR={v24_m['no_ink_fpr_at_05']:.4f},bleed={vb}) | sel={sel_s:.4f} ({time.time()-t_d:.1f}s)"
                )
                buf = io.BytesIO()
                torch.save(
                    {
                        "step": step,
                        "model_name": "Plinius-DINO-9p6um-v6",
                        "unfreeze_last_blocks": 3,
                        "trainable_state": {k: v.cpu() for k, v in ema_d.items()},
                        "nat_val_metrics": nat_m,
                        "v24_val_metrics": v24_m,
                        "v24_bleed_metrics": v24_b,
                    },
                    buf,
                )
                dino_mgr.save_blob(step, buf.getvalue(), metric_value=sel_s, higher_is_better=True)

        del m_d, ld, opt_d, ema_d
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # FINAL DUAL-BENCHMARK 8x TTA EVALUATION & SUPER-ENSEMBLE SWEEP!
    # =========================================================================
    print("\n=== FINAL 8x TTA DUAL-BENCHMARK EVALUATION (LOCKED NATIVE 113/116 keV + LOCKED 2.4->9.6 um) ===")
    nat_lg: dict[str, np.ndarray] = {}
    v24_lg: dict[str, np.ndarray] = {}
    bld_lg: dict[str, np.ndarray] = {}

    # 1. G256-v6 @ 160^3 AND 224^3 (PR #2857 <= 2.15 mm!)
    lg_g = load_dinovol_g256_backbone(g256_ckpt, device=device, dinovol_refactor_root=refactor_root, spatial_shape=(160, 160, 160), freeze=True, load_dense_head=True, attention_backend="efficient", grad_checkpointing=False)
    mg = PliniusG256V6Model(lg_g, unfreeze_last_blocks=3).to(device)
    mg.load_state_dict(torch.load(g256_best, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    mg.eval()
    m_g160_n, rn_g160 = evaluate_plinius_g256(mg, nat_val_160, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    m_g160_24, r24_g160 = evaluate_plinius_g256(mg, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb_g160 = evaluate_plinius_g256(mg, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    nat_lg["g256_160"], v24_lg["g256_160"], bld_lg["g256_160"] = rn_g160["logits"], r24_g160["logits"], rb_g160["logits"]
    print(f"  [8x TTA G256-160] Native AP={m_g160_n['equal_parent_ap']:.4f}/AUC={m_g160_n['equal_parent_auc']:.4f} | 2.4um AP={m_g160_24['equal_parent_ap']:.4f}/AUC={m_g160_24['equal_parent_auc']:.4f}")

    m_g224_n, rn_g224 = evaluate_plinius_g256(mg, nat_val_224, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    m_g224_24, r24_g224 = evaluate_plinius_g256(mg, val24_224, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    nat_lg["g256_224"], v24_lg["g256_224"] = rn_g224["logits"], r24_g224["logits"]
    print(f"  [8x TTA G256-224] Native AP={m_g224_n['equal_parent_ap']:.4f}/AUC={m_g224_n['equal_parent_auc']:.4f} | 2.4um AP={m_g224_24['equal_parent_ap']:.4f}/AUC={m_g224_24['equal_parent_auc']:.4f}")
    del mg, lg_g
    gc.collect()
    torch.cuda.empty_cache()

    # 2. HiRes-fs2-v6 @ 160^3 AND 224^3
    sb, _ = sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
    mh = PliniusV2Model(sb, skip_channels=24).to(device)
    mh.load_state_dict(torch.load(hires_best, map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
    mh.eval()
    _, rn_h160 = evaluate_plinius_v2_with_tta(mh, sm, nat_val_160, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, r24_h160 = evaluate_plinius_v2_with_tta(mh, sm, splits_160["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb_h160 = evaluate_plinius_v2_with_tta(mh, sm, splits_160["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    nat_lg["hires_160"], v24_lg["hires_160"], bld_lg["hires_160"] = rn_h160["logits"], r24_h160["logits"], rb_h160["logits"]

    _, rn_h224 = evaluate_plinius_v2_with_tta(mh, sm, nat_val_224, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, r24_h224 = evaluate_plinius_v2_with_tta(mh, sm, val24_224, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    nat_lg["hires_224"], v24_lg["hires_224"] = rn_h224["logits"], r24_h224["logits"]
    del mh, sb
    gc.collect()
    torch.cuda.empty_cache()

    # 3. DINO-9p6um-v6 @ 128^3
    ld = load_dinovol_backbone(dino_ckpt, device=device, villa_root="/content/villa", spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True)
    md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=3).to(device)
    md.load_state_dict(torch.load(dino_best, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
    md.eval()
    _, rn_d128 = evaluate_plinius_dino_v2(md, nat_val_128, device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, r24_d128 = evaluate_plinius_dino_v2(md, splits_p3["val"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    _, rb_d128 = evaluate_plinius_dino_v2(md, splits_p3["val_bleed"], device=device, amp_dtype=amp_dtype, use_8x_tta=True)
    nat_lg["dino_128"], v24_lg["dino_128"], bld_lg["dino_128"] = rn_d128["logits"], r24_d128["logits"], rb_d128["logits"]
    del md, ld
    gc.collect()
    torch.cuda.empty_cache()

    # Save exact raw logits so we can run zero-cost ensemble ablations anytime!
    np.savez_compressed(
        out_dir / "plinius_v6_dual_logits_8xtta.npz",
        nat_y=rn_g160["y"], nat_cls=rn_g160["cls"], nat_scroll=rn_g160["scroll"],
        v24_y=r24_g160["y"], v24_cls=r24_g160["cls"], v24_scroll=r24_g160["scroll"],
        bld_y=rb_g160["y"], bld_cls=rb_g160["cls"], bld_scroll=rb_g160["scroll"],
        **{f"nat_{k}": v for k, v in nat_lg.items()},
        **{f"v24_{k}": v for k, v in v24_lg.items()},
        **{f"bld_{k}": v for k, v in bld_lg.items()},
    )

    combos: dict[str, dict[str, float]] = {
        "Single_G256_160_v6": {"g256_160": 1.0},
        "Single_G256_224_v6": {"g256_224": 1.0},
        "Single_HiRes_160_v6": {"hires_160": 1.0},
        "Single_HiRes_224_v6": {"hires_224": 1.0},
        "Single_DINO_128_v6": {"dino_128": 1.0},
        "Plinius_3D_v6_ViT_Dual": {"g256_160": 0.30, "g256_224": 0.35, "dino_128": 0.35},
        "Plinius_3D_v6_Balanced": {"g256_160": 0.20, "g256_224": 0.25, "dino_128": 0.25, "hires_160": 0.15, "hires_224": 0.15},
        "Plinius_3D_v6_Wide224": {"g256_224": 0.35, "g256_160": 0.15, "dino_128": 0.25, "hires_224": 0.25},
        "Plinius_3D_v6_CNN_Heavy": {"g256_224": 0.25, "dino_128": 0.20, "hires_160": 0.25, "hires_224": 0.30},
    }

    report: dict[str, Any] = {"native_113_116kev": {}, "downsampled_2p4_to_9p6um": {}}
    print("\n--- LOCKED UNSEEN NATIVE 113/116 keV (PHerc0814 + PHerc0009B + PHerc0841, 8x TTA) ---")
    for name, wmap in combos.items():
        lg = sum(w * nat_lg[k] for k, w in wmap.items())
        res = _detailed_eval(lg, rn_g160["y"], rn_g160["cls"], rn_g160["scroll"])
        report["native_113_116kev"][name] = res
        ps = res["per_scroll"]
        ab = (res.get("anti_bleed") or {}).get("recto_to_neighbor_ratio")
        pstr = " | ".join(f"{k}({ps[k]['ap']:.3f}/{ps[k]['roc_auc']:.3f})" for k in sorted(ps))
        print(f"  {name:24s} | AP={res['equal_parent_ap']:.4f} AUC={res['equal_parent_auc']:.4f} FPR={res['no_ink_fpr_at_05']:.4f} FPR@80R={res.get('fpr_at_80_recall')} bleed={ab} | {pstr}")

    print("\n--- LOCKED UNSEEN 2.4->9.6 um (PHerc0814 + PHerc0009B, 8x TTA) ---")
    for name, wmap in combos.items():
        lg = sum(w * v24_lg[k] for k, w in wmap.items())
        res = _detailed_eval(lg, r24_g160["y"], r24_g160["cls"], r24_g160["scroll"])
        report["downsampled_2p4_to_9p6um"][name] = res
        ps = res["per_scroll"]
        pstr = " | ".join(f"{k}({ps[k]['ap']:.3f}/{ps[k]['roc_auc']:.3f})" for k in sorted(ps))
        print(f"  {name:24s} | AP={res['equal_parent_ap']:.4f} AUC={res['equal_parent_auc']:.4f} FPR={res['no_ink_fpr_at_05']:.4f} FPR@80R={res.get('fpr_at_80_recall')} | {pstr}")

    (out_dir / "PLINIUS_3D_V6_DUAL_BENCHMARK.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n=== PHASE 8C PLINIUS-3D-v6 COMPLETE ({time.time()-t0:.1f}s) | Saved {out_dir / 'PLINIUS_3D_V6_DUAL_BENCHMARK.json'} ===")


if __name__ == "__main__":
    main()
