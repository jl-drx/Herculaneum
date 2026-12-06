"""Track B Frontier Architecture: DinoStos-3D (DINOVOL + stos Hybrid + Anti-Bleed).

Designed for the $150,000 3D Ink Detection Prize (10 Jan 2027) and general
segmentation-free volumetric ink recovery:
1. Fuses frozen/LoRA 3D DINOVOL embeddings (explicitly allowed per ScrollPrize
   PR #2836) into a pretrained ``stos`` 3D U-Net via a zero-initialized gated
   residual adapter so training starts smoothly from the exact ``stos`` baseline.
2. Adds a lightweight auxiliary recto/verso sheet-face head supervised by
   ``pherc1667-two-faced`` and ``stos`` negative classes (``verso``,
   ``verso_fibre``, ``air``) to suppress cross-sheet ink bleed.
3. Operates strictly within a single <= 2.5 mm 3D crop (e.g. 128^3 or 256^3 at
   8-9 um) with zero external mesh or segmentation dependency.

Import-safe on lightweight CPU hosts without PyTorch; full nn.Module classes
activate automatically on Colab GPU runtimes where PyTorch is installed.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    from torch import nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local Windows light host
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


@dataclass(frozen=True)
class DinoStosConfig:
    stos_field_width: int = 48
    dino_embed_dim: int = 480
    adapter_hidden_dim: int = 96
    use_dino_fusion: bool = True
    use_sheet_aux_head: bool = True
    aux_sheet_loss_weight: float = 0.25
    anti_bleed_loss_weight: float = 0.15
    per_channel_gate: bool = True
    init_gate: float = 0.0
    adapter_dropout: float = 0.15


if HAS_TORCH:

    class DinoFeatureAdapter3D(nn.Module):
        """Gated residual fusion of 3D DINOVOL patch grids into the stos 3D field.

        Supports both exact zero-init scalar gating (``per_channel_gate=False``)
        and fast-adapting per-channel gating (``per_channel_gate=True``) with
        spatial dropout to prevent cross-scroll overfitting.
        """

        def __init__(
            self,
            dino_dim: int,
            field_width: int,
            hidden_dim: int = 96,
            *,
            per_channel_gate: bool = True,
            init_gate: float = 0.0,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.GroupNorm(num_groups=min(16, dino_dim), num_channels=dino_dim),
                nn.Dropout3d(p=dropout) if dropout > 0 else nn.Identity(),
                nn.Conv3d(dino_dim, hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=min(8, hidden_dim), num_channels=hidden_dim),
                nn.GELU(),
                nn.Conv3d(hidden_dim, field_width, kernel_size=3, padding=1, bias=True),
            )
            if per_channel_gate:
                self.gate = nn.Parameter(torch.full((1, field_width, 1, 1, 1), float(init_gate)))
            else:
                self.gate = nn.Parameter(torch.full((1,), float(init_gate)))

        def gate_abs_mean(self) -> float:
            return float(torch.tanh(self.gate).abs().mean().item())

        def forward(
            self,
            stos_field: torch.Tensor,
            dino_grid: torch.Tensor,
        ) -> torch.Tensor:
            # dino_grid: [B, C_dino, d, h, w] -> trilinear align to stos_field [B, C_f, D, H, W]
            if dino_grid.shape[2:] != stos_field.shape[2:]:
                dino_up = F.interpolate(
                    dino_grid,
                    size=stos_field.shape[2:],
                    mode="trilinear",
                    align_corners=False,
                )
            else:
                dino_up = dino_grid
            delta = self.proj(dino_up)
            return stos_field + torch.tanh(self.gate) * delta


    class DinovolProbe3D(nn.Module):
        """Standalone lightweight 3D ink probe directly on frozen DINOVOL grids.

        Measures the pure cross-scroll ink signal already encoded by DINOVOL-8um
        with zero stos backbone involvement.
        """

        def __init__(self, dino_dim: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
            super().__init__()
            self.head = nn.Sequential(
                nn.GroupNorm(num_groups=min(16, dino_dim), num_channels=dino_dim),
                nn.Dropout3d(p=dropout),
                nn.Conv3d(dino_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
                nn.GELU(),
                nn.Conv3d(hidden_dim, 1, kernel_size=1),
            )

        def forward_logits_grid(self, dino_grid: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
            logits = self.head(dino_grid)  # [B, 1, gd, gh, gw]
            if logits.shape[2:] != target_shape:
                logits = F.interpolate(logits, size=target_shape, mode="trilinear", align_corners=False)
            return logits


    class SheetFaceAuxiliaryHead(nn.Module):
        """Predicts 3-class local geometry [air, verso/bulk, recto-face] from 3D field."""

        def __init__(self, field_width: int, hidden_dim: int = 48) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv3d(field_width, hidden_dim, kernel_size=1),
                nn.GELU(),
                nn.Conv3d(hidden_dim, 3, kernel_size=1),
            )

        def forward(self, field: torch.Tensor) -> torch.Tensor:
            return self.net(field)


    class DinoStosWrapper(nn.Module):
        """Wraps a pretrained ScrollPrize ``stos`` backbone with DINOVOL + sheet-face heads."""

        def __init__(self, stos_model: nn.Module, cfg: DinoStosConfig) -> None:
            super().__init__()
            self.stos = stos_model
            self.cfg = cfg
            self.dino_adapter = (
                DinoFeatureAdapter3D(
                    cfg.dino_embed_dim,
                    cfg.stos_field_width,
                    cfg.adapter_hidden_dim,
                    per_channel_gate=cfg.per_channel_gate,
                    init_gate=cfg.init_gate,
                    dropout=cfg.adapter_dropout,
                )
                if cfg.use_dino_fusion
                else None
            )
            self.sheet_head = (
                SheetFaceAuxiliaryHead(cfg.stos_field_width)
                if cfg.use_sheet_aux_head
                else None
            )

        def forward_field(
            self,
            ct_VDHW: torch.Tensor,
            valid_VDHW: torch.Tensor,
            spacing_V: torch.Tensor,
            dino_grid: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            field = self.stos(ct_VDHW, valid_VDHW, spacing_V)
            if self.dino_adapter is not None and dino_grid is not None:
                field = self.dino_adapter(field, dino_grid)
            sheet_logits = self.sheet_head(field) if self.sheet_head is not None else None
            return field, sheet_logits


    def anti_bleed_penalty(
        ink_logits_Q: torch.Tensor,
        is_off_recto_mask_Q: torch.Tensor,
        *,
        margin: float = -2.0,
    ) -> torch.Tensor:
        """Penalize confident positive ink logits on verso / inter-sheet / air voxels.

        ``margin`` sets the target upper logit bound for non-recto voxels
        (sigmoid(-2.0) ~= 0.12), suppressing cross-sheet bleed without crushing
        gradient stability.
        """
        mask = is_off_recto_mask_Q.bool()
        if not mask.any():
            return ink_logits_Q.new_zeros(())
        excess = F.relu(ink_logits_Q[mask] - margin)
        return excess.square().mean()
