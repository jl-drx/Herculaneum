"""Track B Legal Inference-Only Dev Audit of Plinius-3D-v5 Across All 13 Grand Prize Top-Z Regions.

100% COMPLIANT with Vesuvius Challenge $150,000 3D Ink Detection Prize rules (`34_prizes.md` L81):
  "You may run your model on the reserved regions during development, e.g. to inspect predictions
   or choose hyperparameters, but your final model must be trained only on other data, reproducibly
   from what you submit."

STRICTLY INFERENCE-ONLY (`torch.no_grad()`):
  - ZERO training, fine-tuning, pseudo-labeling, or checkpoint updates.
  - Saves visual diagnostic PNGs + scorecard strictly under `/MyDrive/Herculaneum/v2/track_b/reserved_topz_dev_audit/`.
  - Evaluates Official B0 (`stos`) vs `Plinius-3D-v5` (`MultiScale-B`, loaded directly from the
    SHA-256 release bundle) across all 13 `grand-prize-2027` top-z thirds to measure readiness
    against the $150k winning bar (>= 5 of 13 scrolls with >= 10 consecutive readable letters).
  - Compute-budgeted: ~12-15 min on Colab L4 (~1.1 CU).
"""
from __future__ import annotations

import gc
import json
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

from herculaneum_v2.catalog import FRONTIER_MODELS, TARGET_SCROLLS, fetch_live_scroll_assets
from herculaneum_v2.colab_runtime import select_gpu_profile
from herculaneum_v2.dinovol_loader import load_dinovol_backbone
from herculaneum_v2.plinius_submit import resolve_pr2857_crop_side
from herculaneum_v2.plinius_v2 import PliniusV2Model
from herculaneum_v2.stos_runner import load_stos_model_module
from herculaneum_v2.train_dinostos import open_s3_zarr_array

from plinius_infer import _ensure_hf_ckpt, _infer_cnn_logits_at_side, infer_plinius_volume  # type: ignore
from run_phase5a_scale_loso_colab import PliniusDino9p6V2Model  # type: ignore
from run_track_a_v7_megawide_polarity_colab import compute_flat_jacobian_mask  # type: ignore
from run_track_a_wide_unwrap_and_posctrl_colab import _trace_smooth_2d_sheet  # type: ignore


class PliniusV5SheetEvaluator:
    """Persistent GPU evaluator for Official B0 and Plinius-3D-v5 on arbitrary 3D sheet points."""

    def __init__(
        self,
        release_dir: Path,
        ckpt_dir: Path,
        device: torch.device,
        amp_dtype: Any,
        *,
        load_b0: bool = True,
        villa_root: str = "/content/villa",
    ) -> None:
        self.device = device
        self.amp_dtype = amp_dtype
        self.use_amp = device.type == "cuda"
        self.sm = load_stos_model_module(villa_root)

        stos_ckpt = _ensure_hf_ckpt("stos", ckpt_dir)
        dino_ckpt = _ensure_hf_ckpt("dinovol_9p6um", ckpt_dir)

        self.m_b0 = None
        if load_b0:
            self.m_b0, _ = self.sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
            self.m_b0.eval()

        self.dinos: list[tuple[Any, float]] = []
        for fn_pt, n_blk, w in [
            ("plinius_dino_9p6um_v3_s1.pt", 3, 0.32),
            ("plinius_dino_9p6um_v2.pt", 2, 0.13),
            ("plinius_dino_9p6um_v3_s3.pt", 3, 0.10),
        ]:
            ld = load_dinovol_backbone(
                dino_ckpt, device=device, villa_root=villa_root, spatial_shape=(128, 128, 128), freeze=True, load_dense_head=True
            )
            md = PliniusDino9p6V2Model(ld, unfreeze_last_blocks=n_blk).to(device)
            md.load_state_dict(torch.load(release_dir / fn_pt, map_location="cpu", weights_only=False)["trainable_state"], strict=False)
            md.eval()
            self.dinos.append((md, w))

        sb, _ = self.sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        self.m_hires = PliniusV2Model(sb, skip_channels=24).to(device)
        self.m_hires.load_state_dict(torch.load(release_dir / "plinius_hires_fs2_v4_160.pt", map_location="cpu", weights_only=False)["plinius_v2_state"], strict=True)
        self.m_hires.eval()

        self.m_p3b, _ = self.sm.load_checkpoint(stos_ckpt, weights="teacher", device=device)
        self.m_p3b.load_state_dict(torch.load(release_dir / "plinius_p3b_stos_fs4.pt", map_location="cpu", weights_only=False)["stos_state"], strict=True)
        self.m_p3b.eval()

    @torch.no_grad()
    def _run_tiles(
        self,
        ct_slab: np.ndarray,
        pts_zyx: np.ndarray,
        side: int,
        step: int,
        fn: Any,
    ) -> np.ndarray:
        D, H, W = ct_slab.shape
        margin = side // 4
        z_lo, z_hi = int(pts_zyx[:, 0].min()), int(pts_zyx[:, 0].max())
        y_lo, y_hi = int(pts_zyx[:, 1].min()), int(pts_zyx[:, 1].max())
        x_lo, x_hi = int(pts_zyx[:, 2].min()), int(pts_zyx[:, 2].max())

        def _st(lo: int, hi: int, lim: int) -> list[int]:
            s0 = max(0, min(lo - margin, lim - side))
            res = [s0]
            while res[-1] + side - margin < hi and res[-1] + side < lim:
                nxt = min(res[-1] + step, lim - side)
                if nxt == res[-1]:
                    break
                res.append(nxt)
            return res

        acc = np.zeros((pts_zyx.shape[0],), dtype=np.float64)
        wgt = np.zeros((pts_zyx.shape[0],), dtype=np.float64)
        for tz in _st(z_lo, z_hi, D):
            for ty in _st(y_lo, y_hi, H):
                for tx in _st(x_lo, x_hi, W):
                    in_c = (
                        (pts_zyx[:, 0] >= tz + 10) & (pts_zyx[:, 0] <= tz + side - 11)
                        & (pts_zyx[:, 1] >= ty + 10) & (pts_zyx[:, 1] <= ty + side - 11)
                        & (pts_zyx[:, 2] >= tx + 10) & (pts_zyx[:, 2] <= tx + side - 11)
                    )
                    idx = np.where(in_c)[0]
                    if idx.size == 0:
                        continue
                    sub = ct_slab[tz : tz + side, ty : ty + side, tx : tx + side]
                    if int(sub.max()) == 0:
                        continue
                    loc = pts_zyx[idx] - np.array([tz, ty, tx], dtype=np.float32)
                    dist = np.max(np.abs(loc - side / 2.0), axis=1) / (side / 2.0)
                    wp = np.clip(1.2 - dist, 0.1, 1.0)
                    lg = fn(sub, loc)
                    acc[idx] += lg * wp
                    wgt[idx] += wp
        return np.where(wgt > 0, acc / np.maximum(wgt, 1e-8), -6.0).astype(np.float32)

    @torch.no_grad()
    def eval_fast_triage_vit(self, ct_slab: np.ndarray, pts_zyx: np.ndarray) -> np.ndarray:
        """Ultra-fast single-ViT (`Plinius-DINO-9.6um-v3-s1`) triage score for picking the cleanest top-z sheet."""
        md = self.dinos[0][0]
        def _fn(sub: np.ndarray, loc: np.ndarray) -> np.ndarray:
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
            pts_t = torch.from_numpy(loc).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                return md.forward_ink(ct_t, [pts_t]).float().cpu().numpy()
        lg = self._run_tiles(ct_slab, pts_zyx, 128, 84, _fn)
        return (1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))).astype(np.float32)

    @torch.no_grad()
    def eval_b0(self, ct_slab: np.ndarray, pts_zyx: np.ndarray, spacing_um: float) -> np.ndarray:
        assert self.m_b0 is not None
        sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=self.device)
        def _fn(sub: np.ndarray, loc: np.ndarray) -> np.ndarray:
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
            val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(self.device)
            pts_t = torch.from_numpy(loc).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                f = self.m_b0(ct_t, val_t, sp_t)
                return self.sm.ink_logits(self.m_b0.ink, self.sm.sample_field(f[0], pts_t, 4)).float().cpu().numpy()
        lg = self._run_tiles(ct_slab, pts_zyx, 128, 76, _fn)
        return (1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))).astype(np.float32)

    @torch.no_grad()
    def eval_plinius_v5(self, ct_slab: np.ndarray, pts_zyx: np.ndarray, spacing_um: float) -> np.ndarray:
        """Full Asymmetric Multi-FOV Plinius-3D-v5 (MultiScale-B) strictly inside PR #2857 <= 2.50 mm!"""
        wide_side, _ = resolve_pr2857_crop_side(224, spacing_um)
        sp_t = torch.tensor([float(spacing_um)], dtype=torch.float32, device=self.device)
        out_lg = np.zeros((pts_zyx.shape[0],), dtype=np.float64)

        for md, w in self.dinos:
            def _fn_d(sub: np.ndarray, loc: np.ndarray, _m: Any = md) -> np.ndarray:
                ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
                pts_t = torch.from_numpy(loc).to(self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    return _m.forward_ink(ct_t, [pts_t]).float().cpu().numpy()
            out_lg += w * self._run_tiles(ct_slab, pts_zyx, 128, 76, _fn_d)

        def _fn_h(sub: np.ndarray, loc: np.ndarray) -> np.ndarray:
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
            val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(self.device)
            pts_t = torch.from_numpy(loc).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                f2 = self.m_hires(ct_t, val_t, sp_t)
                return self.sm.ink_logits(self.m_hires.stos.ink, self.sm.sample_field(f2[0], pts_t, 2)).float().cpu().numpy()
        out_lg += 0.15 * self._run_tiles(ct_slab, pts_zyx, 160, 96, _fn_h)
        out_lg += 0.15 * self._run_tiles(ct_slab, pts_zyx, wide_side, 136, _fn_h)

        def _fn_p(sub: np.ndarray, loc: np.ndarray) -> np.ndarray:
            ct_t = torch.from_numpy(sub.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
            val_t = torch.from_numpy(sub > 0).unsqueeze(0).to(self.device)
            pts_t = torch.from_numpy(loc).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                f4 = self.m_p3b(ct_t, val_t, sp_t)
                return self.sm.ink_logits(self.m_p3b.ink, self.sm.sample_field(f4[0], pts_t, 4)).float().cpu().numpy()
        out_lg += 0.15 * self._run_tiles(ct_slab, pts_zyx, wide_side, 136, _fn_p)

        return (1.0 / (1.0 + np.exp(-np.clip(out_lg, -20.0, 20.0)))).astype(np.float32)


def find_mid_radius_papyrus_seeds(arr_ct_l2: Any, z_l0: int, n_seeds: int = 3) -> list[tuple[int, int]]:
    """Auto-locate clean mid-radius papyrus seeds at level-0 (y, x) from a single level-2 XY slice."""
    z2 = int(np.clip(z_l0 // 4, 0, arr_ct_l2.shape[0] - 1))
    sl = np.asarray(arr_ct_l2[z2], dtype=np.uint8)
    H2, W2 = sl.shape
    pap = (sl >= 55) & (sl <= 215)
    ys, xs = np.where(pap)
    if ys.size < 500:
        return [(H2 * 2, W2 * 2)]
    cy, cx = float(ys.mean()), float(xs.mean())
    r_all = np.hypot(ys - cy, xs - cx)
    r_max = float(np.percentile(r_all, 96))
    seeds: list[tuple[int, int]] = []
    # Sample n_seeds spaced around clean mid-radius ring (0.45 * r_max)
    for k in range(n_seeds):
        ang = (2.0 * np.pi * k) / float(n_seeds) + 0.4
        ty = int(np.clip(round(cy + 0.45 * r_max * np.sin(ang)), 200, H2 - 201))
        tx = int(np.clip(round(cx + 0.45 * r_max * np.cos(ang)), 200, W2 - 201))
        # Snap to highest papyrus-density 32x32 block within +/-48 l2 px
        best_score, best_yx = -1.0, (ty * 4, tx * 4)
        for dy in (-32, 0, 32):
            for dx in (-32, 0, 32):
                py, px = int(np.clip(ty + dy, 160, H2 - 161)), int(np.clip(tx + dx, 160, W2 - 161))
                blk = sl[py - 16 : py + 16, px - 16 : px + 16]
                frac_pap = float(((blk >= 60) & (blk <= 200)).mean())
                frac_bright = float((blk >= 225).mean())
                sc = frac_pap - 2.0 * frac_bright
                if sc > best_score:
                    best_score, best_yx = sc, (py * 4, px * 4)
        seeds.append(best_yx)
    return seeds


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    release_dir = drive_root / "releases" / "plinius_3d_v5_submission"
    out_dir = drive_root / "track_b" / "reserved_topz_dev_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK B LEGAL TOP-Z DEV AUDIT (ALL 13 GRAND PRIZE VOLUMES) | GPU={profile.tier} ===")
    print("Rule L81 compliance: INFERENCE-ONLY dev inspection (ZERO training on reserved top-z regions!).")

    evaluator = PliniusV5SheetEvaluator(release_dir, ckpt_dir, device, amp_dtype, load_b0=True)
    gp_scrolls = [t for t in TARGET_SCROLLS if t.grand_prize_2027]
    # Put PHerc1447 & PHerc0800 first as known-ink calibration anchors
    order_pref = {"PHerc1447": 0, "PHerc0800": 1, "PHerc0268": 2, "PHerc1203": 3, "PHerc0191": 4, "PHerc0211": 12}
    gp_scrolls.sort(key=lambda t: (order_pref.get(t.scroll, 6), t.scroll))

    import matplotlib.pyplot as plt  # type: ignore

    slab_D, slab_H, slab_W = 576, 704, 704
    u_len, v_len = 512, 640
    results: list[dict[str, Any]] = []

    for tgt in gp_scrolls:
        ts = time.time()
        scroll = tgt.scroll
        Z, Y, X = tgt.shape_zyx
        z_res = int(tgt.reserved_z_start or (2 * Z // 3))
        # Evaluate cleanly inside the top-z third (28% into top-z third, avoiding very top cap damage!)
        z_eval = z_res + max(slab_D // 2 + 128, int(0.28 * (Z - z_res)))
        z_eval = min(z_eval, Z - slab_D // 2 - 128)
        print(f"\n>>> [{scroll}] top-z third [{z_res}..{Z}] | probing z={z_eval} ({tgt.pixel_size_um} um, {tgt.energy_keV:.0f} keV, lasagna={tgt.has_lasagna})")

        try:
            assets = fetch_live_scroll_assets(scroll, tgt.volume_id)
            vol_url = assets["volume_assets"]["ome-zarr"][0].rstrip("/")
            arr_ct = open_s3_zarr_array(vol_url, resolution=0)
            arr_ct_l2 = open_s3_zarr_array(vol_url, resolution=2)
            seeds_yx = find_mid_radius_papyrus_seeds(arr_ct_l2, z_eval, n_seeds=3)
        except Exception as exc:
            print(f"  [{scroll}] asset/seed error: {exc}")
            continue

        if tgt.has_lasagna and "lasagna" in assets["volume_assets"]:
            las_base = assets["volume_assets"]["lasagna"][0].rstrip("/")
            try:
                arr_cos = open_s3_zarr_array(f"{las_base}/{scroll}_cos.ome.zarr", resolution=1)
                arr_nx = open_s3_zarr_array(f"{las_base}/{scroll}_nx.ome.zarr", resolution=2)
                arr_ny = open_s3_zarr_array(f"{las_base}/{scroll}_ny.ome.zarr", resolution=2)
                arr_gm = open_s3_zarr_array(f"{las_base}/{scroll}_grad_mag.ome.zarr", resolution=2)
            except Exception as exc:
                print(f"  [{scroll}] lasagna load error ({exc}); skipping")
                continue

            # Fast 3-seed triage with single ViT (d3s1) to pick the cleanest top-z sheet
            best_cand = None
            for idx_c, (sy, sx) in enumerate(seeds_yx):
                z0 = ((max(64, min(z_eval - slab_D // 2, Z - slab_D - 64))) // 4) * 4
                y0 = ((max(64, min(sy - slab_H // 2, Y - slab_H - 64))) // 4) * 4
                x0 = ((max(64, min(sx - slab_W // 2, X - slab_W - 64))) // 4) * 4
                try:
                    ct_slab = np.asarray(arr_ct[z0 : z0 + slab_D, y0 : y0 + slab_H, x0 : x0 + slab_W], dtype=np.uint8)
                    cos_l1 = np.asarray(arr_cos[z0 // 2 : (z0 + slab_D) // 2, y0 // 2 : (y0 + slab_H) // 2, x0 // 2 : (x0 + slab_W) // 2], dtype=np.uint8)
                    nx_l2 = np.asarray(arr_nx[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                    ny_l2 = np.asarray(arr_ny[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                    gm_l2 = np.asarray(arr_gm[z0 // 4 : (z0 + slab_D) // 4, y0 // 4 : (y0 + slab_H) // 4, x0 // 4 : (x0 + slab_W) // 4], dtype=np.uint8)
                except Exception as exc:
                    print(f"  [{scroll} c{idx_c}] fetch err: {exc}")
                    continue

                gm_sl = gm_l2[gm_l2.shape[0] // 2].astype(np.float32)
                h2, w2 = gm_sl.shape
                ct_m2 = ct_slab[slab_D // 2, ::4, ::4][:h2, :w2]
                vm = np.zeros_like(gm_sl, dtype=bool)
                vm[h2 // 4 : 3 * h2 // 4, w2 // 4 : 3 * w2 // 4] = True
                vm &= (ct_m2 >= 65) & (ct_m2 <= 210)
                if not np.any(vm):
                    continue
                sy2, sx2 = np.unravel_index(int(np.argmax(np.where(vm, gm_sl, -1.0))), gm_sl.shape)
                surf_zyx, surf_nrm, ct_sheet = _trace_smooth_2d_sheet(
                    cos_l1, nx_l2, ny_l2, ct_slab, seed_zyx_local=(slab_D // 2, int(sy2 * 4), int(sx2 * 4)), u_len=u_len, v_len=v_len
                )
                flat = compute_flat_jacobian_mask(surf_zyx)
                flat_frac = float(flat.mean())
                su, sn = surf_zyx[::2, ::2], surf_nrm[::2, ::2]
                Uh, Vh = su.shape[0], su.shape[1]
                p_neg = su.copy()
                p_neg[:, :, 1] = np.clip(p_neg[:, :, 1] - 3.0 * sn[:, :, 0], 4.0, slab_H - 5.0)
                p_neg[:, :, 2] = np.clip(p_neg[:, :, 2] - 3.0 * sn[:, :, 1], 4.0, slab_W - 5.0)
                p_pos = su.copy()
                p_pos[:, :, 1] = np.clip(p_pos[:, :, 1] + 3.0 * sn[:, :, 0], 4.0, slab_H - 5.0)
                p_pos[:, :, 2] = np.clip(p_pos[:, :, 2] + 3.0 * sn[:, :, 1], 4.0, slab_W - 5.0)

                q_neg = evaluator.eval_fast_triage_vit(ct_slab, p_neg.reshape(-1, 3)).reshape(Uh, Vh)
                q_pos = evaluator.eval_fast_triage_vit(ct_slab, p_pos.reshape(-1, 3)).reshape(Uh, Vh)
                fm = flat[::2, ::2]
                if fm.sum() < 200:
                    fm = np.ones((Uh, Vh), dtype=bool)
                s_neg = float(np.percentile(q_neg[fm], 99.5) - np.median(q_neg[fm]))
                s_pos = float(np.percentile(q_pos[fm], 99.5) - np.median(q_pos[fm]))
                tri_score = max(s_neg, s_pos) * (0.4 + 0.6 * flat_frac)
                print(f"    cand {idx_c} seed=({z0+slab_D//2},{y0+int(sy2*4)},{x0+int(sx2*4)}) flat={flat_frac:.2f} vit_spread={max(s_neg,s_pos):.3f} score={tri_score:.3f}")
                if best_cand is None or tri_score > best_cand["tri_score"]:
                    best_cand = {
                        "tri_score": tri_score,
                        "world_seed": [z0 + slab_D // 2, y0 + int(sy2 * 4), x0 + int(sx2 * 4)],
                        "ct_slab": ct_slab,
                        "ct_sheet": ct_sheet,
                        "flat_half": fm,
                        "flat_frac": flat_frac,
                        "p_neg": p_neg,
                        "p_pos": p_pos,
                        "Uh": Uh,
                        "Vh": Vh,
                        "best_is_neg": s_neg >= s_pos,
                    }
                else:
                    del ct_slab, cos_l1, nx_l2, ny_l2, gm_l2

            if best_cand is None:
                continue

            ct_slab = best_cand["ct_slab"]
            Uh, Vh = best_cand["Uh"], best_cand["Vh"]
            pts_main = best_cand["p_neg"] if best_cand["best_is_neg"] else best_cand["p_pos"]
            pts_opp = best_cand["p_pos"] if best_cand["best_is_neg"] else best_cand["p_neg"]

            b0_main = evaluator.eval_b0(ct_slab, pts_main.reshape(-1, 3), tgt.pixel_size_um).reshape(Uh, Vh)
            v5_main = evaluator.eval_plinius_v5(ct_slab, pts_main.reshape(-1, 3), tgt.pixel_size_um).reshape(Uh, Vh)
            v5_opp = evaluator.eval_plinius_v5(ct_slab, pts_opp.reshape(-1, 3), tgt.pixel_size_um).reshape(Uh, Vh)
            fm = best_cand["flat_half"]

            b0_p995, b0_med = float(np.percentile(b0_main[fm], 99.5)), float(np.median(b0_main[fm]))
            v5_p995, v5_med = float(np.percentile(v5_main[fm], 99.5)), float(np.median(v5_main[fm]))
            v5_opp_p995 = float(np.percentile(v5_opp[fm], 99.5))
            v5_pol = v5_p995 - v5_opp_p995
            diff_pos = np.clip(v5_main - v5_opp, 0.0, 1.0)

            fig, axes = plt.subplots(2, 3, figsize=(19, 11.5), dpi=150)
            axes[0, 0].imshow(best_cand["ct_sheet"], cmap="gray", vmin=55, vmax=200)
            axes[0, 0].set_title(f"{scroll} Top-Z Dev Audit (z={best_cand['world_seed'][0]}, {tgt.pixel_size_um} um) | flat={best_cand['flat_frac']:.0%}", fontsize=10, fontweight="bold")
            axes[0, 1].imshow(b0_main, cmap="magma", vmin=0.0, vmax=0.85)
            axes[0, 1].set_title(f"Official B0 (stos) | p995={b0_p995:.3f} med={b0_med:.3f}", fontsize=10)
            axes[0, 2].imshow(v5_main, cmap="magma", vmin=0.0, vmax=0.85)
            axes[0, 2].set_title(f"Plinius-3D-v5 (Best Face) | p995={v5_p995:.3f} med={v5_med:.3f}", fontsize=10, fontweight="bold")
            axes[1, 0].imshow(v5_opp, cmap="magma", vmin=0.0, vmax=0.85)
            axes[1, 0].set_title(f"Plinius-3D-v5 (Opposite Face) | p995={v5_opp_p995:.3f}", fontsize=10)
            axes[1, 1].imshow(diff_pos, cmap="inferno", vmin=0.0, vmax=0.55)
            axes[1, 1].set_title(f"One-Sided Recto Signal (Best - Opp) | pol={v5_pol:+.3f}", fontsize=10)
            axes[1, 2].imshow(best_cand["ct_sheet"][::2, ::2], cmap="gray", vmin=55, vmax=200)
            axes[1, 2].imshow(np.ma.masked_where(v5_main < 0.25, v5_main), cmap="inferno", vmin=0.25, vmax=0.85, alpha=0.82)
            axes[1, 2].set_title(f"Plinius-3D-v5 Overlay | seed={best_cand['world_seed']}", fontsize=10, fontweight="bold")
            for ax in axes.ravel():
                ax.axis("off")
            plt.suptitle(f"INFERENCE-ONLY TOP-Z DEV AUDIT (Rule L81) — {scroll} ({tgt.energy_keV:.0f} keV, {tgt.pixel_size_um} um)", fontsize=12, fontweight="bold")
            plt.tight_layout(h_pad=1.6, w_pad=0.8)
            plt.subplots_adjust(top=0.92)
            png_p = out_dir / f"TOPZ_AUDIT_{scroll}.png"
            fig.savefig(png_p, bbox_inches="tight")
            plt.close(fig)

            rec = {
                "scroll": scroll,
                "volume_id": tgt.volume_id,
                "pixel_size_um": tgt.pixel_size_um,
                "energy_keV": tgt.energy_keV,
                "mode": "lasagna_sheet",
                "world_seed": best_cand["world_seed"],
                "flat_frac": round(best_cand["flat_frac"], 3),
                "b0_p995": round(b0_p995, 4),
                "b0_med": round(b0_med, 4),
                "v5_p995": round(v5_p995, 4),
                "v5_med": round(v5_med, 4),
                "v5_opp_p995": round(v5_opp_p995, 4),
                "v5_polarity": round(v5_pol, 4),
                "png": str(png_p),
                "elapsed_s": round(time.time() - ts, 1),
            }
            results.append(rec)
            print(f"  [DONE {scroll}] v5_p995={v5_p995:.3f} (med={v5_med:.3f}, pol={v5_pol:+.3f}) vs B0={b0_p995:.3f} | flat={best_cand['flat_frac']:.2f} | {rec['elapsed_s']}s")
            del best_cand, ct_slab
            gc.collect()
            torch.cuda.empty_cache()
        else:
            # Non-lasagna Grand Prize scroll (PHerc0211): Pure 3D volumetric slab (256x384x384) B0 vs Plinius-3D-v5!
            sy, sx = seeds_yx[0]
            z0 = ((max(64, min(z_eval - 128, Z - 320))) // 4) * 4
            y0 = ((max(64, min(sy - 192, Y - 448))) // 4) * 4
            x0 = ((max(64, min(sx - 192, X - 448))) // 4) * 4
            raw_u8 = np.asarray(arr_ct[z0 : z0 + 256, y0 : y0 + 384, x0 : x0 + 384], dtype=np.uint8)
            lg_b0 = _infer_cnn_logits_at_side(raw_u8, evaluator.m_b0, evaluator.sm, is_hires=False, spacing_um=tgt.pixel_size_um, crop_side=128, step_size=64, output_stride=2, device=device, amp_dtype=amp_dtype)
            prob_b0 = (1.0 / (1.0 + np.exp(-np.clip(lg_b0, -20.0, 20.0)))).astype(np.float32)
            prob_v5, crop_mm, _ = infer_plinius_volume(raw_u8, mode="v5", spacing_um=tgt.pixel_size_um, release_dir=release_dir, ckpt_dir=ckpt_dir, output_stride=2)

            fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), dpi=150)
            axes[0].imshow(raw_u8[128], cmap="gray", vmin=55, vmax=200)
            axes[0].set_title(f"{scroll} Top-Z Raw CT Mid-Slice (No Lasagna, z={z0+128})", fontsize=10, fontweight="bold")
            axes[1].imshow(prob_b0.max(axis=0), cmap="magma", vmin=0.0, vmax=0.85)
            axes[1].set_title(f"Official B0 3D MIP | p995={np.quantile(prob_b0,0.995):.3f}", fontsize=10)
            axes[2].imshow(prob_v5.max(axis=0), cmap="magma", vmin=0.0, vmax=0.85)
            axes[2].set_title(f"Plinius-3D-v5 3D MIP ({crop_mm:.2f} mm) | p995={np.quantile(prob_v5,0.995):.3f}", fontsize=10, fontweight="bold")
            for ax in axes:
                ax.axis("off")
            plt.tight_layout()
            png_p = out_dir / f"TOPZ_AUDIT_{scroll}.png"
            fig.savefig(png_p, bbox_inches="tight")
            plt.close(fig)

            rec = {
                "scroll": scroll,
                "volume_id": tgt.volume_id,
                "pixel_size_um": tgt.pixel_size_um,
                "energy_keV": tgt.energy_keV,
                "mode": "pure_3d_mip",
                "world_seed": [z0 + 128, y0 + 192, x0 + 192],
                "b0_p995": round(float(np.quantile(prob_b0, 0.995)), 4),
                "v5_p995": round(float(np.quantile(prob_v5, 0.995)), 4),
                "v5_med": round(float(np.median(prob_v5)), 4),
                "v5_polarity": None,
                "png": str(png_p),
                "elapsed_s": round(time.time() - ts, 1),
            }
            results.append(rec)
            print(f"  [DONE {scroll} 3D-MIP] v5_p995={rec['v5_p995']:.3f} vs B0={rec['b0_p995']:.3f} | {rec['elapsed_s']}s")

    results.sort(key=lambda r: float(r.get("v5_p995", 0.0)) - float(r.get("v5_med", 0.0)) + max(0.0, float(r.get("v5_polarity") or 0.0)), reverse=True)
    summary_p = out_dir / "TOPZ_AUDIT_13_SCROLLS.json"
    summary_p.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "scrolls": results}, indent=2), encoding="utf-8")
    print(f"\n=== TOP-Z 13-SCROLL DEV AUDIT COMPLETE ({time.time()-t0:.1f}s) | Saved {summary_p} ===")
    for r in results:
        print(f"  {r['scroll']:10s} ({r['pixel_size_um']:.2f}um {r['energy_keV']:.0f}keV) | v5={r['v5_p995']:.3f} (med={r['v5_med']:.3f}, pol={r.get('v5_polarity')}) | B0={r['b0_p995']:.3f}")


if __name__ == "__main__":
    main()
