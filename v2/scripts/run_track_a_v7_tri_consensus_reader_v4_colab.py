"""Track A v7B (Account #3): 3-Way Cross-Paradigm Consensus (`Plinius-3D-v3` x `reader-v4` x `argus-v3`).

Strictly for Track A First Letters ($50k/scroll) independent verification — NEVER used in Track B!
Combines THREE completely independent ink detection paradigms on our saved 17-slice Mega-Wide
(`~7.8 x 10.2 mm`) unwrapped surface volumes (`SV17_*.npz`):
  1. `Plinius-3D-v3 Champion` (our 0.860 AP / 0.872 AUC pure raw-3D volumetric ViT+CNN ensemble)
  2. `domenicor046/reader-v4` (MIT, PU-trained 3-pixel pen-width stroke 2D surface reader)
  3. `ruiconte/argus-v3` (MIT, 0.853 mean AUC native-9um 2D surface reader)

For each `SV17_*.npz` stack (starting with our known-ink `POSCTRL_PHerc1447_megawide` calibration!):
  - Runs Hann-blended 50%-overlap tiled inference with 4x mirror TTA in BOTH sheet directions
    (`forward` = layers 0..16, `reverse` = layers 16..0) for both `reader-v4` and `argus-v3`.
  - Computes 3-Way Cross-Paradigm Geometric Consensus: `(P_plinius * P_reader4 * P_argus3)^(1/3)`
    plus correlation and top-2% spatial overlap between pure-3D Plinius and 2D readers!
  - Saves publication-grade 6-panel `TRICONSENSUS_*.png` proof sheets to Drive
    `/MyDrive/Herculaneum/v2/track_a/triconsensus_v7/`.
"""
from __future__ import annotations

import copy
import glob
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
VILLA_VESUVIUS_SRC = Path("/content/villa/vesuvius/src")
if str(VILLA_VESUVIUS_SRC) not in sys.path:
    sys.path.insert(0, str(VILLA_VESUVIUS_SRC))

from huggingface_hub import hf_hub_download  # type: ignore
from vesuvius.ink_detection.config import InkConfig  # type: ignore
from vesuvius.ink_detection.models.model import make_model  # type: ignore

from herculaneum_v2.colab_runtime import select_gpu_profile


def _robust_mad_normalize(patch_zyx: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    """Pure-NumPy robust_mad normalization matching vesuvius flat ink training contract."""
    x = np.asarray(patch_zyx, dtype=np.float32)
    lo, hi = np.percentile(x, [p_lo, p_hi])
    x = np.clip(x, lo, hi)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = max(1.4826 * mad, float(np.std(x)), 1e-5)
    return ((x - med) / scale).astype(np.float32)


def _hann_2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1].astype(np.float32)
    wx = np.hanning(w + 2)[1:-1].astype(np.float32)
    return np.maximum(wy[:, None] * wx[None, :], 1e-4)


def load_vesuvius_2d_reader(repo_id: str, filename: str, ckpt_dir: Path, device: torch.device) -> tuple[torch.nn.Module, tuple[int, int, int], str]:
    """Download and strictly load a vesuvius_unet_3d_stem_2d checkpoint (reader-v4 / argus-v3)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p = ckpt_dir / filename
    if not p.exists():
        p = Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(ckpt_dir), token=os.environ.get("HF_TOKEN")))
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg_raw = copy.deepcopy(ck["config"])
    cfg_raw.pop("loss", None)
    cfg = InkConfig.from_mapping(cfg_raw)
    model = make_model(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).eval()
    ps = tuple(int(v) for v in cfg_raw.get("patch_size", (17, 384, 384)))
    norm_mode = str(cfg_raw.get("image_normalization", {}).get("mode", "robust_mad"))
    return model, ps, norm_mode


def infer_2d_reader_both_directions(
    model: torch.nn.Module,
    sv17_u8: np.ndarray,
    patch_size: tuple[int, int, int],
    norm_mode: str,
    *,
    device: torch.device,
    amp_dtype: Any,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Hann-blended 4x-mirror-TTA inference in both normal directions (forward & reverse)."""
    D, H, W = sv17_u8.shape
    pD, pH, pW = patch_size
    assert D == pD, f"Expected {pD} layers, got {D}"

    step_h = max(32, int(round(pH * (1.0 - overlap))))
    step_w = max(32, int(round(pW * (1.0 - overlap))))

    def _starts(span: int, ps: int, step: int) -> list[int]:
        if span <= ps:
            return [0]
        s = list(range(0, span - ps + 1, step))
        if s[-1] < span - ps:
            s.append(span - ps)
        return s

    ys = _starts(H, pH, step_h)
    xs = _starts(W, pW, step_w)
    win = _hann_2d(pH, pW)
    use_amp = device.type == "cuda"

    def _run_one(vol_u8: np.ndarray) -> np.ndarray:
        acc = np.zeros((H, W), dtype=np.float64)
        wgt = np.zeros((H, W), dtype=np.float64)
        with torch.no_grad():
            for y0 in ys:
                for x0 in xs:
                    tile = vol_u8[:, y0 : y0 + pH, x0 : x0 + pW]
                    th, tw = tile.shape[1], tile.shape[2]
                    if th < pH or tw < pW:
                        tile = np.pad(tile, [(0, 0), (0, pH - th), (0, pW - tw)], mode="reflect")
                    if "robust" in norm_mode:
                        x_norm = _robust_mad_normalize(tile)
                    else:
                        x_norm = tile.astype(np.float32) / 255.0

                    # 4x mirror TTA (orig, flipY, flipX, flipYX)
                    lg_sum = np.zeros((pH, pW), dtype=np.float32)
                    for fy, fx in ((False, False), (True, False), (False, True), (True, True)):
                        arr = x_norm
                        if fy:
                            arr = arr[:, ::-1, :]
                        if fx:
                            arr = arr[:, :, ::-1]
                        t_in = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0).to(device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            out = model(t_in)
                            lg = out["ink"] if isinstance(out, dict) else out
                        lg_np = lg.squeeze().float().cpu().numpy()
                        if fx:
                            lg_np = lg_np[:, ::-1]
                        if fy:
                            lg_np = lg_np[::-1, :]
                        lg_sum += lg_np
                    prob = 1.0 / (1.0 + np.exp(-np.clip(lg_sum / 4.0, -20.0, 20.0)))
                    acc[y0 : y0 + th, x0 : x0 + tw] += prob[:th, :tw] * win[:th, :tw]
                    wgt[y0 : y0 + th, x0 : x0 + tw] += win[:th, :tw]
        return (acc / np.maximum(wgt, 1e-8)).astype(np.float32)

    return _run_one(sv17_u8), _run_one(sv17_u8[::-1].copy())


def _pick_best_dir(p_fwd: np.ndarray, p_rev: np.ndarray, ct_mid: np.ndarray, ref_plinius: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Choose the stronger ink-bearing reading face (with clean margin contrast) and return (best, opp, tag)."""
    inner = np.zeros_like(ct_mid, dtype=bool)
    inner[24:-24, 24:-24] = True
    pap = inner & (ct_mid >= 70.0)
    if pap.sum() < 200:
        return p_fwd, p_rev, "fwd"
    sf = float(np.percentile(p_fwd[pap], 99.5) - np.median(p_fwd[pap]))
    sr = float(np.percentile(p_rev[pap], 99.5) - np.median(p_rev[pap]))
    # Also check correlation with Plinius-3D if contrast is close
    if abs(sf - sr) < 0.03:
        cf = float(np.corrcoef(p_fwd[pap].ravel(), ref_plinius[pap].ravel())[0, 1])
        cr = float(np.corrcoef(p_rev[pap].ravel(), ref_plinius[pap].ravel())[0, 1])
        if cr > cf:
            return p_rev, p_fwd, "rev"
        return p_fwd, p_rev, "fwd"
    if sr > sf:
        return p_rev, p_fwd, "rev"
    return p_fwd, p_rev, "fwd"


def process_sv17_file(
    npz_path: Path,
    out_dir: Path,
    m_r4: torch.nn.Module,
    ps_r4: tuple[int, int, int],
    nm_r4: str,
    m_a3: torch.nn.Module,
    ps_a3: tuple[int, int, int],
    nm_a3: str,
    *,
    device: torch.device,
    amp_dtype: Any,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt  # type: ignore
    from scipy.ndimage import zoom  # type: ignore

    t0 = time.time()
    lbl = npz_path.stem.replace("SV17_", "")
    d = np.load(npz_path)
    sv17 = d["sv17_u8"]  # [17, U, V]
    plinius_ds = d["best_prob"].astype(np.float32)  # [U/2, V/2]
    U, V = sv17.shape[1], sv17.shape[2]
    ct_mid = sv17[8]  # center sheet layer
    plinius_full = zoom(plinius_ds, (U / plinius_ds.shape[0], V / plinius_ds.shape[1]), order=1).astype(np.float32)
    flat_mask = d["flat_mask"].astype(bool) if "flat_mask" in d else None
    if flat_mask is not None:
        flat_full = zoom(flat_mask.astype(np.float32), (U / flat_mask.shape[0], V / flat_mask.shape[1]), order=0) > 0.5
    else:
        flat_full = np.ones((U, V), dtype=bool)
        flat_full[:24, :] = flat_full[-24:, :] = flat_full[:, :24] = flat_full[:, -24:] = False

    r4_fwd, r4_rev = infer_2d_reader_both_directions(m_r4, sv17, ps_r4, nm_r4, device=device, amp_dtype=amp_dtype)
    a3_fwd, a3_rev = infer_2d_reader_both_directions(m_a3, sv17, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype)

    r4_best, r4_opp, r4_dir = _pick_best_dir(r4_fwd, r4_rev, ct_mid, plinius_full)
    a3_best, a3_opp, a3_dir = _pick_best_dir(a3_fwd, a3_rev, ct_mid, plinius_full)

    # 3-Way Cross-Paradigm Geometric Mean (pure 3D Plinius x 2D PU reader-v4 x 2D SOTA argus-v3!)
    tri_geo = np.cbrt(np.clip(plinius_full, 0, 1) * np.clip(r4_best, 0, 1) * np.clip(a3_best, 0, 1)).astype(np.float32)
    # Polarity-boosted 2D consensus (r4_best - r4_opp) & (a3_best - a3_opp)
    r4_pol = np.clip(r4_best - r4_opp, 0.0, 1.0)
    a3_pol = np.clip(a3_best - a3_opp, 0.0, 1.0)

    pap = flat_full & (ct_mid >= 70.0)
    if pap.sum() > 500:
        tri_p995 = float(np.percentile(tri_geo[pap], 99.5))
        tri_med = float(np.median(tri_geo[pap]))
        r4_p995 = float(np.percentile(r4_best[pap], 99.5))
        r4_pol_p995 = float(np.percentile(r4_pol[pap], 99.5))
        a3_p995 = float(np.percentile(a3_best[pap], 99.5))
        a3_pol_p995 = float(np.percentile(a3_pol[pap], 99.5))
        p3_p995 = float(np.percentile(plinius_full[pap], 99.5))
        corr_p_r4 = float(np.corrcoef(plinius_full[pap].ravel(), r4_best[pap].ravel())[0, 1])
        corr_p_a3 = float(np.corrcoef(plinius_full[pap].ravel(), a3_best[pap].ravel())[0, 1])
        corr_r4_a3 = float(np.corrcoef(r4_best[pap].ravel(), a3_best[pap].ravel())[0, 1])
    else:
        tri_p995 = tri_med = r4_p995 = r4_pol_p995 = a3_p995 = a3_pol_p995 = p3_p995 = 0.0
        corr_p_r4 = corr_p_a3 = corr_r4_a3 = 0.0

    # Composite 3-Way Consensus Score
    tri_score = 100.0 * max(0.0, tri_p995 - tri_med) + 50.0 * min(r4_pol_p995, a3_pol_p995) + 30.0 * max(0.0, corr_p_r4) + 30.0 * max(0.0, corr_r4_a3)

    # Display stretch (65th -> 99.5th percentile) recommended by Reader V4 card for crisp letter legibility
    def _stretch(img: np.ndarray) -> np.ndarray:
        lo, hi = float(np.percentile(img[pap], 65.0)), float(np.percentile(img[pap], 99.5)) if pap.sum() > 200 else (0.0, 1.0)
        return np.clip((img - lo) / max(hi - lo, 0.05), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(21, 13), dpi=150)
    axes[0, 0].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
    axes[0, 0].set_title(f"{lbl} — Center Sheet CT ({U}x{V} px)", fontsize=11)
    axes[0, 1].imshow(plinius_full, cmap="magma", vmin=0.0, vmax=0.85)
    axes[0, 1].set_title(f"1) Plinius-3D-v3 (Pure 3D) | p995={p3_p995:.3f}", fontsize=11)
    axes[0, 2].imshow(_stretch(r4_best), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 2].set_title(f"2) Reader-V4 (2D PU Thin-Stroke, {r4_dir}) | p995={r4_p995:.3f} pol={r4_pol_p995:.3f}", fontsize=11)
    axes[1, 0].imshow(_stretch(a3_best), cmap="gray", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(f"3) Argus-V3 (2D SOTA 9um, {a3_dir}) | p995={a3_p995:.3f} pol={a3_pol_p995:.3f}", fontsize=11)
    axes[1, 1].imshow(tri_geo * flat_full, cmap="inferno", vmin=0.05, vmax=max(0.45, tri_p995))
    axes[1, 1].set_title(f"3-Way Consensus (Plinius x R4 x A3)^(1/3) | p995={tri_p995:.3f} | r(3D,R4)={corr_p_r4:.2f}", fontsize=11)
    axes[1, 2].imshow(ct_mid, cmap="gray", vmin=55, vmax=200)
    ov_thr = max(0.22, float(np.percentile(tri_geo[pap], 94.0))) if pap.sum() > 200 else 0.30
    axes[1, 2].imshow(np.ma.masked_where((~flat_full) | (tri_geo < ov_thr), tri_geo), cmap="inferno", vmin=ov_thr, vmax=max(ov_thr + 0.25, tri_p995), alpha=0.88)
    axes[1, 2].set_title(f"3-Way Consensus Overlay | TriScore={tri_score:.1f} | r(R4,A3)={corr_r4_a3:.2f}", fontsize=11)
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    png_name = f"TRICONSENSUS_{int(round(max(0.0, tri_score))):03d}_{lbl}.png"
    fig.savefig(out_dir / png_name, bbox_inches="tight")
    plt.close(fig)

    rec = {
        "label": lbl,
        "source": str(npz_path),
        "png": png_name,
        "tri_score": round(float(tri_score), 1),
        "tri_p995": round(tri_p995, 4),
        "tri_med": round(tri_med, 4),
        "plinius_p995": round(p3_p995, 4),
        "r4_dir": r4_dir,
        "r4_p995": round(r4_p995, 4),
        "r4_pol_p995": round(r4_pol_p995, 4),
        "a3_dir": a3_dir,
        "a3_p995": round(a3_p995, 4),
        "a3_pol_p995": round(a3_pol_p995, 4),
        "corr_plinius_r4": round(corr_p_r4, 3),
        "corr_plinius_a3": round(corr_p_a3, 3),
        "corr_r4_a3": round(corr_r4_a3, 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [{lbl:28s}] TriScore={rec['tri_score']:5.1f} | tri_p995={rec['tri_p995']:.3f} | "
        f"3D={rec['plinius_p995']:.3f} R4={rec['r4_p995']:.3f}(pol={rec['r4_pol_p995']:.3f}) "
        f"A3={rec['a3_p995']:.3f}(pol={rec['a3_pol_p995']:.3f}) | "
        f"r(3D,R4)={rec['corr_plinius_r4']:+.2f} r(R4,A3)={rec['corr_r4_a3']:+.2f} | {rec['elapsed_s']}s"
    )
    return rec


def main() -> None:
    t0 = time.time()
    cache_dir = Path("/content/cache")
    ckpt_dir = cache_dir / "checkpoints"
    drive_root = Path("/content/drive/MyDrive/Herculaneum/v2")
    out_dir = drive_root / "track_a" / "triconsensus_v7"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = select_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if profile.precision == "bfloat16" else torch.float16
    print(f"=== TRACK A v7B: 3-WAY CROSS-PARADIGM CONSENSUS (Plinius-3D-v3 x Reader-V4 x Argus-V3) | GPU={profile.tier} ===")

    m_r4, ps_r4, nm_r4 = load_vesuvius_2d_reader("domenicor046/reader-v4", "reader-v4.pth", ckpt_dir, device)
    print(f"[2D Reader] STRICT-loaded domenicor046/reader-v4 | patch={ps_r4} norm={nm_r4}")
    m_a3, ps_a3, nm_a3 = load_vesuvius_2d_reader("ruiconte/argus-v3", "argus-v3.pth", ckpt_dir, device)
    print(f"[2D Reader] STRICT-loaded ruiconte/argus-v3      | patch={ps_a3} norm={nm_a3}")

    # Collect ALL saved SV17 stacks from v6 + v7 (POSCTRL_PHerc1447 FIRST as golden visual proof!)
    search_dirs = [
        drive_root / "track_a" / "megawide_v6_champion",
        drive_root / "track_a" / "megawide_v7_polarity",
    ]
    seen: set[str] = set()
    records: list[dict[str, Any]] = []

    def _scan_and_run() -> int:
        paths = []
        for sd in search_dirs:
            if sd.exists():
                paths.extend(sorted(sd.glob("SV17_*.npz")))
        # Put POSCTRL first!
        paths.sort(key=lambda p: (0 if "POSCTRL" in p.name else 1, p.name))
        ran = 0
        for p in paths:
            key = str(p)
            if key in seen:
                continue
            # Ensure file finished writing (>1 MB and stable)
            if p.stat().st_size < 1_000_000:
                continue
            seen.add(key)
            rec = process_sv17_file(
                p, out_dir, m_r4, ps_r4, nm_r4, m_a3, ps_a3, nm_a3, device=device, amp_dtype=amp_dtype
            )
            records.append(rec)
            ran += 1
        return ran

    _scan_and_run()

    # Keep polling Drive for up to 45 minutes so every newly finished Account #2 v7 SV17 stack
    # (PHerc0191_s0 + wraps, PHerc0257_s0 + wraps, PHerc1203_s0) gets 3-way verified automatically!
    v7_summary = drive_root / "track_a" / "megawide_v7_polarity" / "MEGAWIDE_V7_POLARITY_SUMMARY.json"
    deadline = time.time() + 45 * 60
    while not v7_summary.exists() and time.time() < deadline:
        time.sleep(30)
        _scan_and_run()
    # Final sweep after v7 finishes
    time.sleep(5)
    _scan_and_run()

    records.sort(key=lambda r: r["tri_score"], reverse=True)
    out_json = out_dir / "TRICONSENSUS_V7_RANKED.json"
    out_json.write_text(json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "ranked": records}, indent=2), encoding="utf-8")
    print(f"\n=== SAVED 3-WAY CONSENSUS SUMMARY ({len(records)} Mega-Wide Columns): {out_json} | elapsed={time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
