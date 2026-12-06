"""Pure-PyTorch loader for ScrollPrize 3D DINOVOL foundation checkpoints on Colab.

Bypasses ``napari`` and monorepo C++ ``vc_reader`` dependencies by importing only
``dinovol_2.model.model`` directly from ``/content/villa/dinovol``.
Explicitly compliant with ScrollPrize/villa PR #2836 (2 Dec 2026) permitting
released Hugging Face DINOVOL checkpoints for the $150k 3D Ink Detection Prize.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any


@dataclass
class LoadedDinovol:
    backbone: Any
    embed_dim: int
    patch_size: tuple[int, int, int]
    checkpoint_path: Path
    step: int | None


def _ensure_dinovol_path(villa_root: str | Path = "/content/villa") -> None:
    dinovol_dir = str(Path(villa_root) / "dinovol")
    if dinovol_dir not in sys.path:
        sys.path.insert(0, dinovol_dir)


def _as_3tuple(v: Any) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (int(v), int(v), int(v))
    t = tuple(int(x) for x in v)
    if len(t) != 3:
        raise ValueError(f"Expected 3-tuple, got {v!r}")
    return t


def load_dinovol_backbone(
    checkpoint_path: str | Path,
    *,
    device: str | Any = "cuda",
    villa_root: str | Path = "/content/villa",
    spatial_shape: tuple[int, int, int] = (128, 128, 128),
    freeze: bool = True,
) -> LoadedDinovol:
    """Load a Hugging Face DINOVOL teacher checkpoint (e.g. ``teacher_step_640000.pt``)."""
    import torch  # type: ignore

    _ensure_dinovol_path(villa_root)
    from dinovol_2.model.model import (  # type: ignore
        DinoVitStudentTeacher,
        _upgrade_weight_norm_state_dict_keys,
    )

    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError(f"DINOVOL checkpoint {ckpt_path} missing config['model']")

    # Extract teacher.backbone.* weights
    branch_state = ckpt.get("teacher") or ckpt.get("student")
    if not isinstance(branch_state, dict):
        raise ValueError(f"DINOVOL checkpoint {ckpt_path} missing teacher/student state")

    backbone_state = {
        k.replace("backbone.", "", 1): v
        for k, v in branch_state.items()
        if k.startswith("backbone.")
    }
    if not backbone_state:
        raise ValueError(f"No backbone.* keys found in {ckpt_path}")
    backbone_state = _upgrade_weight_norm_state_dict_keys(backbone_state)

    backbone = DinoVitStudentTeacher._build_backbone(model_cfg)
    backbone.load_state_dict(backbone_state, strict=True)

    patch_size = _as_3tuple(model_cfg.get("patch_size", (8, 8, 8)))
    if getattr(backbone, "embedding_type", "default") == "deeper":
        backbone.global_crops_size = spatial_shape
        backbone.local_crops_size = spatial_shape
        ref_shape = tuple(s // p for s, p in zip(spatial_shape, patch_size))
        backbone.global_ref_feat_shape = ref_shape
        backbone.local_ref_feat_shape = ref_shape

    dev = torch.device(device)
    backbone = backbone.to(dev)
    if freeze:
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

    embed_dim = int(getattr(backbone, "embed_dim", model_cfg.get("embed_dim", 480)))
    return LoadedDinovol(
        backbone=backbone,
        embed_dim=embed_dim,
        patch_size=patch_size,
        checkpoint_path=ckpt_path,
        step=ckpt.get("step"),
    )


def extract_dinovol_grid(
    loaded: LoadedDinovol,
    ct_BDHW: Any,
    *,
    amp_dtype: Any = None,
) -> Any:
    """Extract 3D spatial feature grid ``[B, C_dino, D//p, H//p, W//p]`` from raw CT [0, 1].

    Applies per-crop robust standardization before invoking the DINOVOL teacher
    backbone so contrast variations across scrolls/energies are normalized.
    """
    import torch  # type: ignore

    B, D, H, W = ct_BDHW.shape
    pz, py, px = loaded.patch_size
    gd, gh, gw = D // pz, H // py, W // px

    # Per-crop z-score standardization (safe on CUDA/bf16)
    x = ct_BDHW.float()
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
    x = ((x - mean) / std).unsqueeze(1)  # [B, 1, D, H, W]

    use_amp = (amp_dtype is not None) and (ct_BDHW.device.type == "cuda")
    with torch.amp.autocast(device_type=ct_BDHW.device.type, dtype=amp_dtype, enabled=use_amp):
        out = loaded.backbone.forward_features(x)

    # Handle dict or tensor return conventions across dinovol v2/v3
    if isinstance(out, dict):
        tokens = (
            out.get("x_norm_patchtokens")
            if out.get("x_norm_patchtokens") is not None
            else out.get("patch_tokens")
        )
        if tokens is None:
            # Fallback: strip CLS/register tokens from full token sequence
            full = out.get("x_prenorm") or out.get("x_norm")
            n_patches = gd * gh * gw
            tokens = full[:, -n_patches:, :]
    else:
        n_patches = gd * gh * gw
        tokens = out[:, -n_patches:, :] if out.ndim == 3 else out

    if tokens.ndim == 3:
        # [B, gd*gh*gw, C] -> [B, C, gd, gh, gw]
        grid = tokens.transpose(1, 2).reshape(B, -1, gd, gh, gw)
    elif tokens.ndim == 5:
        grid = tokens
    else:
        raise RuntimeError(f"Unexpected DINOVOL token shape: {tuple(tokens.shape)}")
    return grid
