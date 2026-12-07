---
license: mit
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-ink-detection
  - volumetric-segmentation
  - ct-imaging
  - archaeology
  - pytorch
library_name: pytorch
---

# Plinius-3D-v6.1: Asymmetric Multi-FOV + Compass-RoPE Native-Synchrotron Direct 3D Volumetric Ink Detector

**`Plinius-3D-v6.1`** is an open-source (MIT) pure-3D volumetric ink detector for **8.6–9.6 µm synchrotron CT scans of intact carbonised Herculaneum papyrus scrolls**, built for the **Vesuvius Challenge \$150,000 3D Ink Detection Prize** and **\$20,000 Monthly Progress Prize**.

- **Zero Surface Mesh or Segmentation Input:** Predicts calibrated 3D ink probability directly from raw `uint8` 3D CT voxels (`--bbox`, `--z-range`, or `--whole-volume`) and outputs VC3D/Napari-compatible chunked `uint8` Zarr (`--out-zarr`).
- **PR #2857 Strictly Compliant (`<= 2.50 mm` Single-Crop Locality):** Every prediction inside the inner `128³` core depends strictly on voxels inside ONE `<= 224³` (`2.150 mm` at `9.6 µm`, `1.935 mm` at `8.64 µm`) CT cube — zero voxels outside the crop, with automatic spacing guard on coarser scans.
- **PR #2836 Compliant Backbones Only:** Built exclusively atop official allowlisted `scrollprize/g256_compassrope_qknorm_step_781000`, `scrollprize/dinovol_ps8_9.6um_101626`, and `scrollprize/stos` foundation checkpoints.
- **Gate 1 Zero-Leakage Audited:** Trained and Platt-calibrated strictly on `PHerc1667` (`z_l2 <= 6272`), `PHerc0139`, `PHercParis4`, and `PHerc0500P2`. **Zero** voxels from the reserved top-z third of any of the 13 `grand-prize-2027` volumes or from `PHerc0841` were touched (`TRAINING_DATA_MANIFEST.json`, `Gate 1: PASS`).

---

## Certified Dual-Domain Benchmark Performance (8× TTA)

### Locked Unseen `2.4→9.6 µm` (`PHerc0814` + `PHerc0009B`, `93,000` pts)

| Model | Max Crop (mm) | Unseen AP ↑ | Unseen AUC ↑ | Blank-Papyrus FPR (`≥0.5`) ↓ | FPR @ 80% Recall ↓ | Z-Disjoint `PHerc1667` AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Official B0** (`scrollprize/stos` `fs4`) | 1.23 mm | 0.5534 | 0.5627 | 0.00% | 83.49% | 0.8163 |
| `Plinius-3D-v5` (`TriFOV`, 5 models, `278.8 MB`) | 2.15 mm | 0.8870 | 0.9136 | **0.00%** | 20.19% | 0.9100 |
| Single `Plinius-G256-v6.1` (`224³` solo) | 2.15 mm | 0.8853 | 0.8829 | — | — | — |
| 🏆 **`Plinius-3D-v6.1 Champion`** *(3 models, `195.7 MB`)* | **2.15 mm** | **0.9313** *(+0.378)* | **0.9334** *(+0.371)* | **0.72%** | **10.24%** | **0.9232** |

Per-scroll `2.4→9.6 µm`: **`PHerc0009B` = `0.9689 AP / 0.9508 AUC / 0.00% FPR / 1.05% FPR@80R`**; **`PHerc0814` = `0.8938 AP / 0.9161 AUC / 1.00% FPR / 14.01% FPR@80R`** (vs Official B0 `0.3483 / 0.4144 / 95.65%`).

### Locked Unseen Clean Native `113/116 keV` (`PHerc0814` + `PHerc0009B` + `PHerc0841`, `18,473` HR-verified pts)

| Model | Native AP ↑ | Native AUC ↑ | Blank-Papyrus FPR (`≥0.5`) ↓ | `PHerc0841` (`9.37 µm`) AP / AUC |
|---|---:|---:|---:|---:|
| **Official B0** (`scrollprize/stos` `fs4` CNN) | 0.3497 | 0.4818 | — | `0.335 / 0.443` |
| `Plinius-3D-v5` (`MultiScale-B`) | 0.5110 | 0.6105 | 1.49% | — |
| 🏆 **`Plinius-3D-v6.1 Champion`** *(3-model calibrated)* | **0.5447** *(+0.195)* | **0.6521** *(+0.170)* | **1.10%** | **`0.6235 / 0.6835`** *(0.00% FPR)* |
| 🏆 **`Plinius-3D-v6.1 ViT-Dual`** *(G256 + DINO-128)* | **0.5504** *(+0.201)* | **0.6656** *(+0.184)* | 2.45% | **`0.6462 / 0.7094`** *(0.32% FPR)* |

---

## Architecture: Dual-ViT + HiRes-CNN Asymmetric Multi-FOV Ensemble (`195.70 MB`, 3 Checkpoints)

Inside `PliniusV6Engine.predict_single_crop_3d(crop_u8)`, all 3 models operate strictly within ONE `<= 224³` (`<= 2.15 mm`) CT cube using concentric sub-crops and zero-leakage Platt affine calibration (`prior_shift = -1.0`):

### Included Release Files (`manifest.json`)

| File | Architecture & Input Norm | Crop Side(s) | Ensemble Weight | Platt `(a, b)` | Size | SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---|
| `plinius_g256_v61.pt` | `g256_compassrope_qknorm_step_781000` (`Normalize("robust")`) + 384-d 3D FPN | `160³` + `224³` | `0.25 + 0.15` | `(1.7285, +2.6825)` | `71.38 MB` | `a16cb9f3...` |
| `plinius_dino_9p6um_v6.pt` | `DINOVOL-9.6um` 3D ViT (`raw [0,1]`) + 640-d 3D FPN + Two-Faced head | `128³` | `0.35` | `(0.6303, +2.0901)` | `25.97 MB` | `a7647ba3...` |
| `plinius_hires_fs2_v6.pt` | `PliniusHiResRefiner3D` (`stos` + stride-2 3D CT skip, `raw [0,1]`) | `160³` + `224³` | `0.15 + 0.10` | `(1.1584, +2.9139)` | `98.35 MB` | `cdbe0ccb...` |
| `manifest.json` | Exact SHA-256 digests, Platt parameters & ensemble recipe | — | — | — | `1.1 KB` | metadata |
| `TRAINING_DATA_MANIFEST.json` | Exact training volumes, S3 URLs & Gate-1 audit | — | — | — | `0.7 KB` | audit |
| `PLINIUS_3D_V6_DUAL_AUDIT.json` | Full dual-domain & per-scroll benchmark JSON | — | — | — | `11.3 KB` | audit |
| `PLINIUS_3D_V6_PRIZE_CERTIFICATE.json` | Programmatic PR #2857 + PR #2836 + Gate 1 certificate | — | — | — | `7.1 KB` | audit |

---

## Quickstart Usage

```bash
# Run Plinius-3D-v6.1 on a 3D bbox or z-ROI of any live S3 or local OME-Zarr scan:
python v2/scripts/plinius_infer.py \
  --mode v6 \
  --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --bbox 4856,3588,4158,5112,3844,4414 \
  --spacing-um 8.64 \
  --hf-repo <YOUR_HF_REPO_ID> \
  --out-dir ./plinius_v6_out \
  --out-zarr ./plinius_v6_out/plinius_v6_ink.zarr
```

Pass `--bbox z0,y0,x0,z1,y1,x1` for a targeted 3D subvolume, `--z-range z0,z1` for full-XY z-ROI evaluation, or `--whole-volume` to stream an entire scroll in 256-slice Z slabs with seamless Z-context padding.

---

## License & Provenance

- **Plinius-3D-v6.1 code & fine-tuned weights:** MIT License (`LICENSE`).
- **Upstream foundation backbones:** `scrollprize/g256_compassrope_qknorm_step_781000`, `scrollprize/dinovol_ps8_9.6um_101626`, and `scrollprize/stos` (Vesuvius Challenge / ScrollPrize, PR #2836 allowlisted).
- **Training datasets:** `scrollprize/stos` labels (`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0500P2`), `scrollprize/pherc1667-two-faced` (`z_l2 <= 6272`), and Gate-1 clean native `113 keV` labels (`PHerc0139`, `PHerc0500P2`). Full provenance in `TRAINING_DATA_MANIFEST.json`.
