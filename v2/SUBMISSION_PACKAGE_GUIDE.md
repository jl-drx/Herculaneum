# Plinius-3D-v5 Official Prize Submission Playbook

This guide contains everything needed to publish and submit **`Plinius-3D-v5`** to:
1. **Vesuvius Challenge \$20,000 Monthly Progress Prize** *(December 2026 cycle — Deadline: **Dec 31, 2026 11:59pm PT**; organizers explicitly favor early-in-the-month open-source releases!)*
2. **Vesuvius Challenge \$150,000 3D Ink Detection Prize** *(Deadline: **Jan 10, 2027 11:59pm PT**)*

---

## 1. Pre-Submission Checklist (Exact Actions Required by Project Owner)

Everything on the code, weights, compliance audit, figures, and verification side is complete and self-contained. Only **3 owner-controlled publication steps** remain before submitting the Google Forms:

### Step A — Publish Open-Source Code (MIT License Already Committed at Root `LICENSE`)
> **Important Note:** The repository `jl-drx/Herculaneum` is currently **private** (per root `README.md`). Both prizes require open-source release under a permissive license (MIT is already included in `LICENSE`).
- **Option 1 (Cleanest):** Create a public GitHub repository (e.g. `https://github.com/jl-drx/plinius-3d`) containing `LICENSE`, `v2/` (code, tests, figures, demo notebook, technical report, and model card), and a clean top-level `README.md`.
- **Option 2:** Make `jl-drx/Herculaneum` public (merging `frontier/v2-colab` → `main` or linking directly to the `frontier/v2-colab` release tag `v5.0.0`).

### Step B — Upload the 278.8 MB Self-Contained Weights Bundle to Hugging Face Hub
The complete, SHA-256-verified release folder is already built on Google Drive at:
```
/content/drive/MyDrive/Herculaneum/v2/releases/plinius_3d_v5_submission/
```
It contains all 5 checkpoints (`278.79 MB` total), `manifest.json`, `TRAINING_DATA_MANIFEST.json`, `PER_SCROLL_AUDIT_V5.json`, `PLINIUS_3D_V5_PRIZE_CERTIFICATE.json`, and all 3 publication figures (`FIG1`–`FIG3`).

Run this snippet from Colab (with your **Write** `HF_TOKEN` in Colab Secrets) to publish to Hugging Face in ~20 seconds:
```python
import os, shutil
from pathlib import Path
from huggingface_hub import HfApi

HF_REPO_ID = "jl-drx/plinius-3d-v5"  # Choose your HF username/repo
RELEASE_DIR = Path("/content/drive/MyDrive/Herculaneum/v2/releases/plinius_3d_v5_submission")

# Copy the ready-to-publish Hugging Face Model Card as README.md inside the release folder
shutil.copy2("/content/Herculaneum/v2/HUGGINGFACE_MODEL_CARD.md", RELEASE_DIR / "README.md")
shutil.copy2("/content/Herculaneum/LICENSE", RELEASE_DIR / "LICENSE")

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True, private=False)
api.upload_folder(
    folder_path=str(RELEASE_DIR),
    repo_id=HF_REPO_ID,
    repo_type="model",
    commit_message="Release Plinius-3D-v5 (Asymmetric Multi-FOV 3D Ink Detector, MIT)",
)
print(f"Published! https://huggingface.co/{HF_REPO_ID}")
```

### Step C — Verify One-Line Public Pull & Submit Official Forms
Once Step A & Step B are live, test the public `--hf-repo` flag once:
```bash
python v2/scripts/plinius_infer.py \
  --mode v5 \
  --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --bbox 4856,3588,4158,5112,3844,4414 \
  --spacing-um 8.64 \
  --hf-repo jl-drx/plinius-3d-v5 \
  --out-dir /content/plinius_v5_verify \
  --out-zarr /content/plinius_v5_verify/ink.zarr
```

---

## 2. Official Submission Form #1: \$20,000 Monthly Progress Prize (December 2026)

- **Official Form URL:** https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform
- **Deadline:** December 31, 2026, 11:59pm PT *(Submit early in December!)*
- **Recommended Community Post:** Share `FIG1`, `FIG2`, `FIG3`, GitHub link, Hugging Face link, and the 1-click Colab notebook in the Vesuvius Challenge Discord `#progress-prizes` / `#ink-detection` channel right after publishing!

### Ready-to-Paste Submission Summary (Monthly Progress Prize)

**Project Title:**
> Plinius-3D-v5: Asymmetric Multi-Field-of-View Direct 3D Volumetric Ink Detection for 8.6–9.6 µm Herculaneum Scrolls (MIT Open Source)

**What We Built & Why It Advances the Vesuvius Challenge:**
> Official direct-3D volumetric ink baselines (`scrollprize/stos-25.57m-linear-fs4.pt`) perform strongly on 2.4–4.0 µm scans but degrade sharply on intact 8.6–9.6 µm Herculaneum scroll scans (`0.5536 AP / 0.5623 AUC` on held-out `PHerc0814` + `PHerc0009B`, and `0.3808–0.4238 AP` in full Leave-One-Scroll-Out CV on `PHerc0139` and `PHercParis4`).
>
> **`Plinius-3D-v5`** is a compact (`278.8 MB` total, 5 checkpoints), MIT-licensed, pure-3D volumetric ink detector that operates **directly on raw 3D CT voxels with zero surface segmentation or mesh required**, strictly inside the PR #2857 `<= 2.50 mm` single-crop locality rule (`224³ = 2.150 mm` at `9.6 µm`, `1.935 mm` at `8.64 µm`):
>
> - **Quantitative Breakthrough (+0.333 AP / +0.353 AUC over Official B0):** On locked held-out unseen scrolls (`PHerc0814` + `PHerc0009B`, 8× TTA), `Plinius-3D-v5` achieves **`0.8870 AP` (`TriFOV`) / `0.9152 AUC` (`MultiScale-B`)**, **`0.0000` blank-papyrus FPR at 0.5**, **`20.19%` FPR at 80% recall**, and **`7.56×` Z-disjoint recto-vs-neighbor anti-bleed separation** (`PHerc1667`). This pure-3D detector surpasses SOTA 2D surface-render models (`argus-v3`: `0.853` mean AUC / `25.7%` mean FPR@80R) without any surface mesh.
> - **Asymmetric Multi-FOV Architectural Law:** Controlled bit-for-bit matched crop-expansion ablations (`128³ → 160³ → 192³ → 224³`) showed that 3D ViTs (`scrollprize/dinovol_ps8_9.6um_101626` + pretrained 640-d 3D FPN `PointDenseHead`) peak at their native `128³` (`1.23 mm`) grid (`0.8205 AP / 0.8457 AUC`), while translation-equivariant 3D CNNs (`Plinius-HiRes-fs2` + calibrated `stos`) scale dramatically to `160³–224³` (`1.54–2.15 mm`). Fusing concentric `128³` 3D ViTs with wider `160³–224³` 3D CNNs strictly inside a single `<= 2.50 mm` crop delivers maximally decorrelated errors (`+0.0272 AP`, `+0.0430 AUC`, `-6.55% FPR@80R`, `+0.68× anti-bleed` over our `128³` ensemble).
> - **Real Unseen Scroll Proof:** On unseen 8.64 µm `PHerc1447` (Gate-1 safe lower-2/3 Z), `Plinius-3D-v5` recovers razor-sharp Greek characters with crisp one-sided recto polarity directly from 3D voxels where Official B0 produces diffuse noise (`FIG1`). On unseen 8.64 µm `PHerc0483B`, direct 3D volumetric inference suppresses blank-papyrus false positives by >10× vs B0 (`FIG2`).
> - **Community Integration & Turnkey Reproducibility:** Includes a standalone CLI (`v2/scripts/plinius_infer.py`) reading S3/local OME-Zarr and writing VC3D/Napari-compatible chunked `uint8` Zarr (`--out-zarr`) for `--bbox`, `--z-range`, or `--whole-volume`, a 1-click Colab notebook (`v2/notebooks/Plinius_3D_v5_Reproducible_Demo.ipynb`), a full SHA-256 release bundle + Hugging Face Model Card, and 16/16 passing unit tests enforcing Gate-1 Zero-Leakage and PR #2857 / PR #2836 compliance.

---

## 3. Official Submission Form #2: \$150,000 3D Ink Detection Prize

- **Official Form URL:** https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform
- **Deadline:** January 10, 2027, 11:59pm PT *(Note: You may submit now once live AND submit an updated version before Jan 10, 2027 if further improvements land!)*

### Official Prize Rule Audit Checklist (Verbatim vs `scrollprize.org/docs/34_prizes.md`)

| Official Requirement | How `Plinius-3D-v5` Satisfies It | Verification Artifact |
|---|---|---|
| Single 3D crop `<= 2.5 mm`, zero voxels outside crop | `PliniusV5Engine.predict_single_crop_3d(crop_u8)` consumes ONE `<= 224³` (`2.150 mm` @ `9.6 µm`, `1.935 mm` @ `8.64 µm`) crop; concentric `_center_subcrop` slices `128³` (ViTs) & `160³` (HiRes) strictly inside the SAME crop; Gaussian blending across overlapping crops only. Dynamic guard auto-steps down on coarser scans. | `v2/scripts/plinius_infer.py`, `v2/tests/test_v2_core.py` (16/16 PASS) |
| Zero segmentation / mesh input; identical weights across all scrolls | Takes raw `uint8` 3D CT voxels + scalar `spacing_um` only; identical 5 checkpoints across all evaluation scrolls. | `manifest.json` (SHA-256 pinned) |
| PR #2836 foundation model rules | Uses ONLY allowlisted `scrollprize/stos` and `scrollprize/dinovol_ps8_9.6um_101626` checkpoints. | `PLINIUS_3D_V5_PRIZE_CERTIFICATE.json` |
| Zero training/tuning/pseudo-labeling on top-z third of 13 Grand Prize volumes | Trained strictly on `PHerc1667` (`z_l2 <= 6272`), `PHerc0139`, `PHercParis4`, `PHerc0500P2`. **0** reserved Grand Prize regions touched; **0** `PHerc0841` crops touched. Enforced programmatically by `LeakageGuard`. | `TRAINING_DATA_MANIFEST.json`, `v2/herculaneum_v2/leakage_guard.py` |
| Script running on whole volume or `z-range` (`z-ROI`) + instructions | `v2/scripts/plinius_infer.py` supports `--whole-volume`, `--z-range z0,z1`, and `--bbox`, streaming 256-slice Z slabs with persistent single-load GPU execution and seamless real Z-context padding, writing chunked `uint8` Zarr (`--out-zarr`). | `v2/scripts/plinius_infer.py`, `v2/README.md`, `v2/notebooks/Plinius_3D_v5_Reproducible_Demo.ipynb` |
| Short write-up (method, training data, false-positive mitigation) | Full technical report with exact per-scroll unseen metrics, LOSO CV, scaling law, and false-positive mitigation analysis. | `v2/PLINIUS_3D_SUBMISSION_REPORT.md` |
| Exact list of EVERY training volume & region with exact coordinates | Machine-generated manifest listing every scroll, S3 URL, crop count, and exact min/max `(z, y, x)` bounds in both level-2 (`9.6 µm`) and level-0 (`2.4 µm`) coordinates. | `TRAINING_DATA_MANIFEST.json` |
| Permissive open-source license | MIT License committed at repository root and release bundle. | `LICENSE` |

### Ready-to-Paste False-Positive & Bleed-Through Mitigation Summary (for 3D Ink Prize Form)
> Achieving high recall at 8.6–9.6 µm is straightforward; suppressing blank-papyrus clouds, delamination/crack edges, and verso/adjacent-wrap bleed-through is the core scientific challenge. `Plinius-3D-v5` addresses this through four complementary mechanisms:
> 1. **Two-Faced Sheet-Face Auxiliary Supervision (`[air, verso, recto]`):** `24.95M` points from `scrollprize/pherc1667-two-faced` (strictly capped to `z_l2 <= 6272` to keep the `PHerc1667` anti-bleed holdout Z-disjoint) are projected onto training crops (`85,194` attached points), teaching the 3D ViT heads explicit recto-vs-verso and air-vs-papyrus polarity (`anti-bleed ratio` increases from `4.09×` to `6.89×–7.56×`).
> 2. **Air-Void-Rim Hard-Negative Mining:** Explicitly samples negative supervision along bright CT air-gap/crack boundaries where standard 3D CNNs otherwise fire false ink edges.
> 3. **Goldilocks Focal BCE (`pos_weight=0.70, gamma=0.5`) + Balanced Per-Scroll Sampling (`35/30/30/5`):** Suppresses over-confident blank-papyrus false positives (`0.0000` blank-papyrus FPR at `0.5` across all unseen evaluation scrolls) and prevents `PHerc1667` overfitting discovered during Leave-One-Scroll-Out CV.
> 4. **Asymmetric Multi-FOV Cross-Architecture Fusion:** Combining local `1.23 mm` 3D ViT stroke experts with wide `1.54–2.15 mm` multi-wrap 3D CNN experts suppresses single-family false positives (driving FPR at 80% recall down from `49.9%` in `P3-B` and `31.5%` in single 3D ViT to **`20.19%`** in `Plinius-3D-v5-TriFOV` while preserving `7.34×–7.56×` recto-to-neighbor separation).
