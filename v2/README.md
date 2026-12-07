# Plinius-3D-v6.1 (`Herculaneum` `v2/`)

**Asymmetric Multi-FOV + Compass-RoPE Native-Synchrotron Direct 3D Volumetric Ink Detection for 8.6–9.6 µm Herculaneum Scrolls**  
MIT Licensed · Pure 3D Voxels (Zero Surface Mesh Required) · PR #2857 (`≤ 2.50 mm`) & PR #2836 Compliant · Gate 1 Zero-Leakage Audited · `195.70 MB` (3 Models)

> **Full Technical Report:** [`PLINIUS_3D_SUBMISSION_REPORT.md`](PLINIUS_3D_SUBMISSION_REPORT.md)  
> **Hugging Face Model Card:** [`HUGGINGFACE_MODEL_CARD.md`](HUGGINGFACE_MODEL_CARD.md)  
> **1-Click Reproducible Colab Demo:** [`notebooks/Plinius_3D_v5_Reproducible_Demo.ipynb`](notebooks/Plinius_3D_v5_Reproducible_Demo.ipynb)  
> **Prize Submission Guide (\$20k Monthly + \$150k 3D Ink Prize):** [`SUBMISSION_PACKAGE_GUIDE.md`](SUBMISSION_PACKAGE_GUIDE.md)

---

## Key Verified Results (8× TTA, Zero-Leakage Locked Unseen Scrolls)

### 1. Locked Unseen `2.4→9.6 µm` (`PHerc0814` + `PHerc0009B`, `93,000` pts)

| Model | Max Crop (mm) | Unseen AP ↑ | Unseen AUC ↑ | Blank-Papyrus FPR (`≥0.5`) ↓ | FPR @ 80% Recall ↓ | Z-Disjoint `PHerc1667` AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Official B0** (`scrollprize/stos` `fs4`) | 1.23 mm | 0.5534 | 0.5627 | 0.00% | 83.49% | 0.8163 |
| `Plinius-3D-v3` (`128³` only) | 1.23 mm | 0.8598 | 0.8722 | **0.00%** | 26.74% | — |
| `Plinius-3D-v5` (`TriFOV`, 5 models, `278.8 MB`) | 2.15 mm | 0.8870 | 0.9136 | **0.00%** | 20.19% | 0.9100 |
| 🏆 **`Plinius-3D-v6.1 Champion`** *(3 models, `195.7 MB`)* | **2.15 mm** | **0.9313** *(+0.378)* | **0.9334** *(+0.371)* | **0.72%** | **10.24%** *(8.2× vs B0)* | **0.9232** |

### 2. Locked Unseen Clean Native `113/116 keV` (`PHerc0814` + `PHerc0009B` + `PHerc0841`, `18,473` HR-verified pts)

| Model | Native AP ↑ | Native AUC ↑ | Blank-Papyrus FPR (`≥0.5`) ↓ | `PHerc0841` (`9.37 µm`) AP / AUC |
|---|---:|---:|---:|---:|
| **Official B0** (`scrollprize/stos` `fs4` CNN) | 0.3497 | 0.4818 | — | `0.335 / 0.443` |
| `Plinius-3D-v5` (`MultiScale-B`) | 0.5110 | 0.6105 | 1.49% | — |
| 🏆 **`Plinius-3D-v6.1 Champion`** *(3-model calibrated)* | **0.5447** *(+0.195)* | **0.6521** *(+0.170)* | **1.10%** | **`0.6235 / 0.6835`** *(0.00% FPR)* |
| 🏆 **`Plinius-3D-v6.1 ViT-Dual`** *(G256 + DINO-128)* | **0.5504** *(+0.201)* | **0.6656** *(+0.184)* | 2.45% | **`0.6462 / 0.7094`** *(0.32% FPR)* |

---

## Quickstart: Run Direct 3D Inference on Any Herculaneum OME-Zarr Volume

`v2/scripts/plinius_infer.py` supports `--mode v6` (default recommended `Plinius-3D-v6.1`) and `--mode v5`, enforces **strict single-crop PR #2857 locality (`≤ 2.50 mm`)**, supports `--bbox`, `--z-range` (z-ROI), or `--whole-volume`, streams multi-slab Z volumes seamlessly with persistent single-load GPU execution, and writes standard **VC3D/Napari-compatible chunked `uint8` Zarr** (`--out-zarr`) plus `.npz` + compliance JSON metadata.

```bash
# Run Plinius-3D-v6.1 on a 3D bounding box or z-ROI of any S3 or local OME-Zarr scan:
python v2/scripts/plinius_infer.py \
  --mode v6 \
  --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --bbox 4856,3588,4158,5112,3844,4414 \
  --spacing-um 8.64 \
  --release-dir /path/to/plinius_3d_v6_submission \
  --out-dir ./plinius_v6_out \
  --out-zarr ./plinius_v6_out/plinius_v6_ink.zarr
```

Replace `--bbox ...` with `--z-range 16198,24297` for full-XY z-ROI evaluation, or `--whole-volume` for an entire scroll. Once hosted on Hugging Face, pass `--hf-repo <org/repo>` in place of `--release-dir`.

---

## Programmatic Guardrails & Local Verification (`17/17` Unit Tests, Zero Scan Data Required)

- **Gate 1 — Zero-Leakage Guard ([`herculaneum_v2/leakage_guard.py`](herculaneum_v2/leakage_guard.py)):** Verifies level-0 ZYX coordinates for all 13 reserved `grand-prize-2027` volumes and blocks any training crop/point overlapping their highest-z third (with 256-voxel safety margin) or locked cross-scroll holdouts (`PHerc0841`).
- **PR #2857 & PR #2836 Audit ([`herculaneum_v2/plinius_submit.py`](herculaneum_v2/plinius_submit.py)):** Enforces `physical_crop_mm <= 2.50 mm` (automatically scaling down on coarser scans), strict concentric sub-cropping inside a single crop, and allowlisted `scrollprize/` foundation backbones (`stos`, `dinovol_ps8_9.6um_101626`, `g256_compassrope_qknorm_step_781000`).
- **Multi-Dimensional Evaluation ([`herculaneum_v2/metrics.py`](herculaneum_v2/metrics.py)):** Equal-parent AP/AUC (preserving one-class regions), blank-papyrus FPR, FPR at 80% recall, and recto-vs-neighbor anti-bleed ratio.

```bash
PYTHONPATH=v2 python -m unittest discover -s v2/tests -v
```
