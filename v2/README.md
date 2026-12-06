# Herculaneum 2.0 (`frontier/v2-colab`)

Colab GPU-first frontier research stack for the **Vesuvius Challenge** (December 2026 — June 2027).

## Architecture & Operating Model (3× Google Colab Pro)

| Colab Pro Slot | Active Track | Purpose |
|---|---|---|
| **Colab Pro #1** | **Track A — Multi-Scroll Discovery Sprint** | Fast GPU 3D volumetric hotspot triage (`stos`) across the **16 unsegmented unread First Letters scrolls** (starting with fresh Nov 2026 scans `PHerc0268`, `PHerc0483B`, plus `PHerc0125`, `PHerc0800` unsegmented regions) + `reader-v4` / `argus-v3` surface verification. |
| **Colab Pro #2** | **Track B — `DinoStos-3D` Frontier Training** | Target **\$150,000 3D Ink Detection Prize (10 Jan 2027)**: `B0` baseline (`scrollprize/stos`) → `B1` physics-matched 8–9 µm fine-tune → `B2` `DINOVOL` 3D feature fusion → `B3` two-faced recto anti-bleed head. |
| **Colab Pro #3** | **Parallel Ablation / Multi-Seed / Unrolling** | Runs paired ablations, `DINOVOL` feature caching, or automated surface growing (`lasagna` / `vc_grow_seg_from_seed`) on Track A hotspots. |

## Core Scientific Guardrails
1. **Gate 1 — Hard-Coded Zero-Leakage Guard (`herculaneum_v2/leakage_guard.py`):** Verified level-0 ZYX bounds for all 13 `grand-prize-2027` volumes; blocks any training crop or scribble entering the reserved highest-z third (with 256-voxel safety margin) or locked validation scrolls (`PHerc0841`). Respects ScrollPrize PR #2836 permitting released Hugging Face `DINOVOL` checkpoints.
2. **Gate 2 — 60-Second Colab GPU Preflight:** Every training notebook checks finite gradients, 1-batch overfit, VRAM footprint, S3/RAM throughput, and atomic Drive checkpoint save/resume before launching long runs.
3. **Gate 3 — Multi-Dimensional Eval (`herculaneum_v2/metrics.py`):** Equal-parent AP/AUC (preserving one-class regions), blank-papyrus FPR, recto-vs-neighbour anti-bleed ratio, forward/reverse z-order asymmetry, and per-stream anti-dilution loss weights.

## 3-Minute Account & Colab Secrets Setup
1. **Weights & Biases (free):** Sign up at https://wandb.ai → Settings → API Keys → copy key.
2. **Hugging Face (free):** Sign up at https://huggingface.co → Settings → Access Tokens → Create **Read** token.
3. **Google Colab Secrets (never commit tokens to Git!):** Open any notebook in Google Colab → click the **🔑 Key icon** on the left sidebar → add:
   - `WANDB_API_KEY` (toggle notebook access **ON**)
   - `HF_TOKEN` (toggle notebook access **ON**)
4. **Shared Drive across 3 Colab Pro accounts:** Share `/MyDrive/Herculaneum/v2/` from your primary Google account with your other 2 accounts (Editor access), and add a Drive shortcut to `MyDrive/Herculaneum/v2` on accounts #2 and #3 so all three GPUs share the exact same `/content/drive/MyDrive/Herculaneum/v2/` path!

## Local Verification (Zero Scan Data Needed)
```bash
PYTHONPATH=v2 python -m unittest discover -s v2/tests -v
```
