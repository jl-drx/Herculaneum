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

# Plinius-3D-v5: Asymmetric Multi-Field-of-View Direct 3D Volumetric Ink Detector

**`Plinius-3D-v5`** is an open-source (MIT) pure-3D volumetric ink detector for **8.6–9.6 µm synchrotron CT scans of intact carbonised Herculaneum papyrus scrolls**, built for the **Vesuvius Challenge \$150,000 3D Ink Detection Prize** and **\$20,000 Monthly Progress Prize**.

- **Zero Surface Mesh or Segmentation Input:** Predicts 3D ink probability directly from raw `uint8` 3D CT voxels (`--bbox`, `--z-range`, or `--whole-volume`) and outputs VC3D/Napari-compatible chunked `uint8` Zarr (`--out-zarr`).
- **PR #2857 Strictly Compliant (`<= 2.50 mm` Single-Crop Locality):** Every prediction inside the inner `128³` core depends strictly on voxels inside ONE `<= 224³` (`2.150 mm` at `9.6 µm`, `1.935 mm` at `8.64 µm`) CT cube — zero voxels outside the crop, with automatic spacing guard on coarser scans.
- **PR #2836 Compliant Backbones Only:** Built exclusively atop official allowlisted `scrollprize/stos` and `scrollprize/dinovol_ps8_9.6um_101626` foundation checkpoints.
- **Gate 1 Zero-Leakage Audited:** Trained strictly on `PHerc1667` (`z_l2 <= 6272`), `PHerc0139`, `PHercParis4`, and `PHerc0500P2`. **Zero** voxels from the reserved top-z third of any of the 13 `grand-prize-2027` volumes or from `PHerc0841` were touched (verified in `TRAINING_DATA_MANIFEST.json`).

---

## Certified Benchmark Performance (Locked Unseen Scrolls: `PHerc0814` + `PHerc0009B`, 8× TTA)

| Model | Max Crop (mm) | Unseen AP ↑ | Unseen AUC ↑ | Blank-Papyrus FPR (`≥0.5`) ↓ | FPR @ 80% Recall ↓ | Anti-Bleed (`PHerc1667` Z-disjoint) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Official B0** (`scrollprize/stos` `fs4`) | 1.23 mm | 0.5536 | 0.5623 | 0.0461 | — | 13.19× |
| `Plinius-3D-v3` (`128³` only) | 1.23 mm | 0.8598 | 0.8722 | **0.0000** | 0.2674 | 7.01× |
| 🏆 **`Plinius-3D-v5` (`MultiScale-B`, default)** | **2.15 mm** | **0.8857** *(+0.332)* | **0.9152** *(+0.353)* | **0.0000** | 0.2206 | **7.56×** |
| 🏆 **`Plinius-3D-v5` (`TriFOV`)** | **2.15 mm** | **0.8870** *(+0.333)* | **0.9136** *(+0.351)* | **0.0000** | **0.2019** | **7.34×** |

Pure-3D `Plinius-3D-v5` (`0.9152 AUC`, `20.19% FPR@80R`, `0.0000 Blank FPR`) outperforms SOTA 2D surface-render detectors (`argus-v3`: `0.853` mean AUC / `25.7%` FPR@80R) **without requiring any unwrapped surface mesh**.

### Giant-Scroll Leave-One-Scroll-Out (LOSO) Generalization (Single 3D ViT Member, 100% Unseen Scroll)

| Held-Out Scroll (140 unseen crops each) | Official B0 `stos` (AP / AUC / FPR) | `Plinius-DINO-9.6um-v2` (8× TTA) | Gain vs B0 |
|---|---:|---:|---:|
| **`PHerc0139`** | `0.3808 / 0.5189 / 10.21%` | **`0.6393 / 0.7243 / 1.65%`** | **`+0.2586 AP`, `+0.2054 AUC`, `-84% FPR`** |
| **`PHercParis4`** | `0.4238 / 0.5590 / 4.90%` | **`0.5676 / 0.6967 / 0.26%`** | **`+0.1438 AP`, `+0.1377 AUC`, `-95% FPR`** |

---

## Architecture: The Asymmetric Multi-FOV Ensemble (`278.79 MB` Total, 5 Checkpoints)

Controlled bit-for-bit matched crop-expansion ablations (`128³ → 160³ → 192³ → 224³`) demonstrated an **Asymmetric Multi-FOV Scaling Law**:
- **3D Vision Transformers (`DINOVOL-9.6um` + pretrained 640-d 3D FPN `PointDenseHead` + Two-Faced `[air, verso, recto]` auxiliary head)** peak on their native `128³` (`1.23 mm`) patch grid (`0.8205 AP / 0.8457 AUC` single model).
- **Translation-equivariant 3D CNNs (`Plinius-HiRes-fs2` & calibrated `stos` `P3-B`)** scale strongly to wider `160³–224³` (`1.54–2.15 mm`) multi-wrap context (`HiRes`: `0.7631 → 0.8132 AP`, anti-bleed `4.16× → 5.50×`).
- Inside `PliniusV5Engine.predict_single_crop_3d(crop_u8)`, all 5 models operate strictly within a single `<= 224³` (`<= 2.15 mm`) CT cube using concentric sub-crops (`128³` core for ViTs, `160³` core + full `224³` for CNNs), fusing maximally decorrelated local stroke precision and multi-wrap papyrus geometry.

### Included Release Files (`manifest.json`)

| File | Architecture | Crop Side | `MultiScale-B` Weight | Size |
|---|---|---:|---:|---:|
| `plinius_dino_9p6um_v3_s1.pt` | `DINOVOL-9.6um` 3D ViT + FPN (3 unfrozen blocks, Two-Faced) | `128³` (`1.23 mm`) | `0.32` | `27.23 MB` |
| `plinius_dino_9p6um_v2.pt` | `DINOVOL-9.6um` 3D ViT + FPN (2 unfrozen blocks, Two-Faced) | `128³` (`1.23 mm`) | `0.13` | `18.80 MB` |
| `plinius_dino_9p6um_v3_s3.pt` | `DINOVOL-9.6um` 3D ViT + FPN (3 unfrozen blocks, seed 3) | `128³` (`1.23 mm`) | `0.10` | `27.23 MB` |
| `plinius_hires_fs2_v4_160.pt` | `PliniusHiResRefiner3D` (`stos` + stride-2 3D CT skip, `160³` polish) | `160³` + `224³` | `0.15 + 0.15` | `103.13 MB` |
| `plinius_p3b_stos_fs4.pt` | Calibrated `stos` 3D CNN (`fs4`, EMA + anti-bleed) | `224³` (`2.15 mm`) | `0.15` | `102.40 MB` |
| `manifest.json` | Exact SHA-256 checksums & ensemble recipes | — | — | metadata |
| `TRAINING_DATA_MANIFEST.json` | Exact training volumes, S3 URLs, and `(z, y, x)` coordinate bounds | — | — | audit |
| `PER_SCROLL_AUDIT_V5.json` | Per-scroll unseen breakdown (`PHerc0814` & `PHerc0009B`) | — | — | audit |
| `PLINIUS_3D_V5_PRIZE_CERTIFICATE.json` | Programmatic PR #2857 + PR #2836 + Gate 1 certificate | — | — | audit |

*(Exact SHA-256 digests and per-scroll breakdown are pinned in `manifest.json` and `PER_SCROLL_AUDIT_V5.json`.)*

---

## Quickstart Usage

```bash
# Run on a z-range (z-ROI) of any live S3 or local OME-Zarr scan and output VC3D-ready uint8 Zarr:
python v2/scripts/plinius_infer.py \
  --mode v5 \
  --zarr-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --z-range 4856,5112 \
  --spacing-um 8.64 \
  --hf-repo <YOUR_HF_REPO_ID> \
  --out-dir ./plinius_v5_out \
  --out-zarr ./plinius_v5_out/plinius_v5_ink.zarr
```

Pass `--bbox z0,y0,x0,z1,y1,x1` for a targeted 3D subvolume, `--z-range z0,z1` for full-XY z-ROI evaluation, or `--whole-volume` to stream an entire scroll in 256-slice Z slabs with seamless Z-context padding.

---

## License & Provenance

- **Plinius-3D-v5 code & fine-tuned weights:** MIT License (`LICENSE`).
- **Upstream foundation backbones:** `scrollprize/stos` and `scrollprize/dinovol_ps8_9.6um_101626` (Vesuvius Challenge / ScrollPrize, PR #2836 allowlisted).
- **Training datasets:** `scrollprize/stos` labels (`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0500P2`) and `scrollprize/pherc1667-two-faced` (`z_l2 <= 6272`). Full coordinate provenance in `TRAINING_DATA_MANIFEST.json`.
