# Plinius-3D-v5 (`Herculaneum` `v2/`)

**Asymmetric Multi-Field-of-View Direct 3D Volumetric Ink Detection for 8.6–9.6 µm Herculaneum Scrolls**  
MIT Licensed · Pure 3D Voxels (Zero Surface Mesh Required) · PR #2857 (`≤ 2.50 mm`) & PR #2836 Compliant · Gate 1 Zero-Leakage Audited

> **Full Technical Report:** [`PLINIUS_3D_SUBMISSION_REPORT.md`](PLINIUS_3D_SUBMISSION_REPORT.md)  
> **Hugging Face Model Card:** [`HUGGINGFACE_MODEL_CARD.md`](HUGGINGFACE_MODEL_CARD.md)  
> **1-Click Reproducible Colab Demo:** [`notebooks/Plinius_3D_v5_Reproducible_Demo.ipynb`](notebooks/Plinius_3D_v5_Reproducible_Demo.ipynb)  
> **Prize Submission Guide (\$20k Monthly + \$150k 3D Ink Prize):** [`SUBMISSION_PACKAGE_GUIDE.md`](SUBMISSION_PACKAGE_GUIDE.md)

---

## Key Verified Results (Locked Unseen Scrolls: `PHerc0814` + `PHerc0009B`, 8× TTA)

| Model | Max Crop (mm) | Unseen AP ↑ | Unseen AUC ↑ | Blank-Papyrus FPR (`≥0.5`) ↓ | FPR @ 80% Recall ↓ | Anti-Bleed (`PHerc1667` Z-disjoint) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Official B0** (`scrollprize/stos` `fs4`) | 1.23 mm | 0.5536 | 0.5623 | 0.0461 | — | 13.19× |
| `Plinius-3D-v3` (`128³` only) | 1.23 mm | 0.8598 | 0.8722 | **0.0000** | 0.2674 | 7.01× |
| 🏆 **`Plinius-3D-v5` (`MultiScale-B`)** | **2.15 mm** | **0.8857** *(+0.332)* | **0.9152** *(+0.353)* | **0.0000** | 0.2206 | **7.56×** |
| 🏆 **`Plinius-3D-v5` (`TriFOV`)** | **2.15 mm** | **0.8870** *(+0.333)* | **0.9136** *(+0.351)* | **0.0000** | **0.2019** | **7.34×** |

Pure-3D `Plinius-3D-v5` (`0.9152 AUC`, `20.2% FPR@80R`, `0.0000 Blank FPR`) surpasses SOTA 2D surface-render detectors (`argus-v3`: `0.853` mean AUC / `25.7%` FPR@80R) **without any surface segmentation or unwrapping**.

---

## Quickstart: Run Direct 3D Inference on Any Herculaneum OME-Zarr Volume

`v2/scripts/plinius_infer.py` enforces **strict single-crop PR #2857 locality (`≤ 2.50 mm`)**, supports `--bbox`, `--z-range` (z-ROI), or `--whole-volume`, streams multi-slab Z volumes seamlessly with persistent single-load GPU execution, and writes standard **VC3D/Napari-compatible chunked `uint8` Zarr** (`--out-zarr`) plus `.npz` + compliance JSON metadata.

```bash
# Run on a z-range (z-ROI) or 3D bounding box of any S3 or local OME-Zarr scan:
python v2/scripts/plinius_infer.py \
  --mode v5 \
  --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --bbox 4856,3588,4158,5112,3844,4414 \
  --spacing-um 8.64 \
  --release-dir /path/to/plinius_3d_v5_submission \
  --out-dir ./plinius_v5_out \
  --out-zarr ./plinius_v5_out/plinius_v5_ink.zarr
```

Replace `--bbox ...` with `--z-range 16198,24297` for full-XY z-ROI evaluation, or `--whole-volume` for an entire scroll. Once hosted on Hugging Face, pass `--hf-repo <org/repo>` in place of `--release-dir`.

---

## Programmatic Guardrails & Local Verification (`16/16` Unit Tests, Zero Scan Data Required)

- **Gate 1 — Zero-Leakage Guard ([`herculaneum_v2/leakage_guard.py`](herculaneum_v2/leakage_guard.py)):** Verifies level-0 ZYX coordinates for all 13 reserved `grand-prize-2027` volumes and blocks any training crop/point overlapping their highest-z third (with 256-voxel safety margin) or locked cross-scroll holdouts (`PHerc0841`).
- **PR #2857 & PR #2836 Audit ([`herculaneum_v2/plinius_submit.py`](herculaneum_v2/plinius_submit.py)):** Enforces `physical_crop_mm <= 2.50 mm` (automatically scaling down on coarser scans), strict concentric sub-cropping inside a single crop, and allowlisted `scrollprize/` foundation backbones (`stos`, `dinovol_ps8_9.6um_101626`).
- **Multi-Dimensional Evaluation ([`herculaneum_v2/metrics.py`](herculaneum_v2/metrics.py)):** Equal-parent AP/AUC (preserving one-class regions), blank-papyrus FPR, FPR at 80% recall, and recto-vs-neighbor anti-bleed ratio.

```bash
PYTHONPATH=v2 python -m unittest discover -s v2/tests -v
```
