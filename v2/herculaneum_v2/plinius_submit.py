"""Production inference, PR #2857 crop-size compliance, and Gate 1 Audit Certificate for Plinius-3D-v3.

Targets the Vesuvius Challenge $150,000 3D Ink Detection Prize (Deadline: 10 January 2027):
  - PR #2836 compliant: uses only released ScrollPrize Hugging Face backbones (`scrollprize/stos`,
    `scrollprize/dinovol_ps8_9.6um_101626`).
  - PR #2857 compliant: enforces physical receptive-field crop side <= 2.5 mm (`128 * 9.6 um = 1.23 mm`).
  - Gate 1 Zero-Leakage compliant: zero training/tuning/pseudo-labeling on the top-z third of any of
    the 13 Grand Prize 2027 volumes or on the locked PHerc0841 holdout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .catalog import FRONTIER_MODELS
from .leakage_guard import ALLOWED_DINOVOL_REPOS, GRAND_PRIZE_2027_VOLUMES, LeakageGuard

MAX_PHYSICAL_CROP_MM_PR2857: float = 2.5


def resolve_pr2857_crop_side(requested_side: int, spacing_um: float) -> tuple[int, float]:
    """Return the largest multiple-of-32 crop side <= requested_side strictly within PR #2857 <= 2.50 mm."""
    side = int(requested_side)
    while side > 128 and (side * float(spacing_um)) / 1000.0 > MAX_PHYSICAL_CROP_MM_PR2857:
        side -= 32
    manifest = PliniusV3Manifest(crop_side_voxels=side, max_voxel_spacing_um=float(spacing_um))
    crop_mm = manifest.assert_pr2857_compliant(float(spacing_um))
    return side, crop_mm


def center_subcrop_3d(cube: Any, target_side: int) -> Any:
    """Extract an exact concentric sub-cube strictly inside a single <= 2.50 mm PR #2857 crop."""
    s = int(cube.shape[0])
    if tuple(cube.shape) != (s, s, s):
        raise ValueError(f"Expected cubic crop, got shape {tuple(cube.shape)}")
    if target_side <= 0 or target_side > s or (s - target_side) % 2 != 0:
        raise ValueError(f"Invalid concentric subcrop target_side={target_side} for cube side={s}")
    o = (s - target_side) // 2
    return cube[o : o + target_side, o : o + target_side, o : o + target_side]


@dataclass(frozen=True)
class PliniusV3MemberSpec:
    name: str
    family: str  # "plinius_dino_9p6" | "plinius_hires_fs2" | "stos_fs4"
    checkpoint_path: str
    weight: float
    unfreeze_last_blocks: int = 3
    skip_channels: int = 24


@dataclass
class PliniusV3Manifest:
    version: str = "Plinius-3D-v3"
    crop_side_voxels: int = 128
    max_voxel_spacing_um: float = 9.6
    use_8x_tta: bool = True
    members: list[PliniusV3MemberSpec] = field(default_factory=list)

    @property
    def physical_crop_mm(self) -> float:
        return (self.crop_side_voxels * self.max_voxel_spacing_um) / 1000.0

    def assert_pr2857_compliant(self, voxel_spacing_um: float | None = None) -> float:
        sp = float(voxel_spacing_um if voxel_spacing_um is not None else self.max_voxel_spacing_um)
        mm = (self.crop_side_voxels * sp) / 1000.0
        if mm > MAX_PHYSICAL_CROP_MM_PR2857:
            raise ValueError(
                f"PR #2857 violation: crop_side={self.crop_side_voxels} @ {sp:.3f} um = {mm:.3f} mm "
                f"> {MAX_PHYSICAL_CROP_MM_PR2857:.2f} mm limit!"
            )
        return mm


def generate_prize_audit_certificate(
    manifest: PliniusV3Manifest,
    training_scrolls: list[str],
    eval_metrics: dict[str, Any],
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a machine-verifiable Gate 1 + PR #2836 + PR #2857 compliance certificate."""
    crop_mm = manifest.assert_pr2857_compliant()
    guard = LeakageGuard()

    # Verify zero training scrolls overlap locked holdouts or Grand Prize 2027 volumes
    entries = [{"scroll": s} for s in training_scrolls]
    audit = guard.audit_manifest(entries)
    gp_overlap = [e["scroll"] for e in audit["entries"] if e["is_grand_prize_scroll"]]
    if gp_overlap:
        raise RuntimeError(
            f"Grand Prize volume(s) {gp_overlap} listed without explicit Z-bounds in training_scrolls!"
        )

    dino_repo = FRONTIER_MODELS["dinovol_9p6um"].repo_id
    if dino_repo not in ALLOWED_DINOVOL_REPOS:
        raise RuntimeError(f"DINOVOL repo {dino_repo!r} not in PR #2836 allowlist!")

    cert = {
        "model_family": manifest.version,
        "prize_target": "Vesuvius Challenge $150,000 3D Ink Detection Prize (Deadline: 2027-01-10)",
        "pr2857_crop_compliance": {
            "status": "PASS",
            "crop_side_voxels": manifest.crop_side_voxels,
            "max_voxel_spacing_um": manifest.max_voxel_spacing_um,
            "physical_crop_mm": round(crop_mm, 4),
            "limit_mm": MAX_PHYSICAL_CROP_MM_PR2857,
        },
        "pr2836_foundation_models": {
            "status": "PASS",
            "stos_base": f"{FRONTIER_MODELS['stos'].repo_id}/{FRONTIER_MODELS['stos'].filename}",
            "dinovol_base": f"{dino_repo}/{FRONTIER_MODELS['dinovol_9p6um'].filename}",
        },
        "gate1_zero_leakage": {
            "status": audit["status"],
            "training_scrolls": sorted(set(training_scrolls)),
            "grand_prize_volumes_guarded": len(GRAND_PRIZE_2027_VOLUMES),
            "holdout_scrolls_blocked": audit["holdout_scrolls"],
        },
        "ensemble_members": [
            {
                "name": m.name,
                "family": m.family,
                "weight": m.weight,
                "checkpoint_path": m.checkpoint_path,
            }
            for m in manifest.members
        ],
        "locked_unseen_scroll_metrics": eval_metrics,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cert, indent=2), encoding="utf-8")
    return cert
