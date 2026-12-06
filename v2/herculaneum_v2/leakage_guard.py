"""Gate 1: Hard-Coded Zero-Leakage Guard for Herculaneum 2.0.

Enforces two non-negotiable scientific and prize-eligibility boundaries:
1. 3D Ink Detection Prize (Deadline 10 Jan 2027): The highest-z third of every
   listed 2027 Grand Prize 8-9 um scroll volume is strictly forbidden from
   training, fine-tuning, pseudo-labeling, or distillation.
   (Exception per ScrollPrize/villa PR #2836: official Hugging Face DINOVOL
   checkpoints released under ``scrollprize/`` are explicitly permitted as
   backbones/features/initializations.)
2. Cross-scroll validation holdouts (e.g., PHerc0841) are strictly blocked from
   training so equal-parent generalization metrics remain uncontaminated.

All level-0 ZYX volume dimensions below were verified directly against the live
``vesuvius-challenge-open-data`` S3 ``0/.zarray`` headers on 2026-12-06.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


class LeakageViolationError(RuntimeError):
    """Raised immediately when any training coordinate overlaps a reserved region."""


@dataclass(frozen=True)
class ReservedRegion:
    scroll: str
    volume_id: str
    shape_zyx: tuple[int, int, int]
    z_reserved_start: int
    z_reserved_end: int
    pixel_size_um: float
    energy_keV: float
    reason: str

    def contains_z(self, z: float, *, margin_voxels: int = 0) -> bool:
        return float(z) >= float(self.z_reserved_start - margin_voxels)

    def overlaps_z_interval(
        self, z0: float, z1: float, *, margin_voxels: int = 0
    ) -> bool:
        if z1 < z0:
            raise ValueError(f"Invalid z interval [{z0}, {z1})")
        cutoff = float(self.z_reserved_start - margin_voxels)
        return float(z1) > cutoff or float(z0) >= cutoff


# Verified live from ScrollPrize/villa prizeEligibility.json + S3 0/.zarray (2026-12-06).
# Highest-z third is conservatively computed as floor(2 * z_max / 3) .. z_max.
GRAND_PRIZE_2027_VOLUMES: tuple[ReservedRegion, ...] = (
    ReservedRegion("PHerc0125", "20250821151825", (20840, 8387, 8387), 13893, 20840, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0191", "20250821151635", (18977, 8387, 8387), 12651, 18977, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0211", "20250821151803", (19416, 7948, 7948), 12944, 19416, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0257", "20250821151750", (18872, 8388, 8388), 12581, 18872, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0268", "20251110183117", (14833, 12145, 12145), 9888, 14833, 8.640, 116.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0358", "20250821151737", (14744, 7783, 7783), 9829, 14744, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0800", "20250521135224", (24298, 9867, 9867), 16198, 24298, 8.640, 116.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0813", "20250821151723", (16993, 7947, 7947), 11328, 16993, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc0826", "20250821151701", (16920, 8169, 8169), 11280, 16920, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc1203", "20250820131727", (18977, 6844, 6844), 12651, 18977, 9.362, 113.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc1218", "20250521120456", (23247, 7593, 7593), 15498, 23247, 8.640, 116.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc1447", "20250521151220", (24297, 8343, 8343), 16198, 24297, 8.640, 116.0, "3d_ink_prize_top_z_third"),
    ReservedRegion("PHerc1545", "20250821151648", (20961, 7506, 7506), 13974, 20961, 9.362, 113.0, "3d_ink_prize_top_z_third"),
)

# ScrollPrize/villa PR #2836 explicit exception for released Hugging Face DINOVOL models.
ALLOWED_DINOVOL_REPOS: frozenset[str] = frozenset({
    "scrollprize/dinovol_8um_ps192_102126",
    "scrollprize/dinovol_ps8_9.6um_101626",
    "scrollprize/dinovol_v2_ps8_with_paris4_352500",
    "scrollprize/dinovol_v2_ps8_supcon3class_step362500",
    "scrollprize/dinovol_v2_ps6_step032350",
    "scrollprize/g256_compassrope_qknorm_step_781000",
})

DEFAULT_HOLDOUT_SCROLLS: frozenset[str] = frozenset({
    "PHerc0841",
})


def _norm_scroll(name: str) -> str:
    return name.strip().replace(".", "").replace(" ", "").lower()


class LeakageGuard:
    """Enforces reserved z-ranges and whole-scroll holdouts on training coordinates."""

    def __init__(
        self,
        *,
        reserved_volumes: Sequence[ReservedRegion] = GRAND_PRIZE_2027_VOLUMES,
        holdout_scrolls: Iterable[str] = DEFAULT_HOLDOUT_SCROLLS,
        safety_margin_voxels: int = 256,
        block_all_other_scans_of_reserved_scrolls: bool = True,
    ) -> None:
        if safety_margin_voxels < 0:
            raise ValueError("safety_margin_voxels must be non-negative")
        self.safety_margin_voxels = int(safety_margin_voxels)
        self.block_all_other_scans_of_reserved_scrolls = bool(
            block_all_other_scans_of_reserved_scrolls
        )
        self._by_scroll: dict[str, ReservedRegion] = {
            _norm_scroll(r.scroll): r for r in reserved_volumes
        }
        self._by_vol: dict[str, ReservedRegion] = {
            r.volume_id: r for r in reserved_volumes
        }
        self._holdout_scrolls: frozenset[str] = frozenset(
            _norm_scroll(s) for s in holdout_scrolls
        )

    def lookup(self, scroll: str, volume_id: str | None = None) -> ReservedRegion | None:
        if volume_id and volume_id in self._by_vol:
            return self._by_vol[volume_id]
        return self._by_scroll.get(_norm_scroll(scroll))

    def assert_training_bbox_allowed(
        self,
        scroll: str,
        bbox_zyx: Sequence[float],
        *,
        volume_id: str | None = None,
        extra_margin_voxels: int = 0,
    ) -> None:
        """Fail loudly if a training 3D bbox (z0, y0, x0, z1, y1, x1) enters any reserve."""
        if len(bbox_zyx) != 6:
            raise ValueError(f"Expected 6-tuple (z0, y0, x0, z1, y1, x1), got {bbox_zyx!r}")
        z0, y0, x0, z1, y1, x1 = (float(v) for v in bbox_zyx)
        if z1 < z0 or y1 < y0 or x1 < x0:
            raise ValueError(f"Degenerate bbox {bbox_zyx!r}")

        norm_s = _norm_scroll(scroll)
        if norm_s in self._holdout_scrolls:
            raise LeakageViolationError(
                f"Training blocked: scroll {scroll!r} is a locked cross-scroll holdout."
            )

        reg = self.lookup(scroll, volume_id)
        if reg is None:
            return

        # 3D Ink Prize rule: any OTHER scan covering the same physical highest-z third
        # is also forbidden. Without a verified cross-scan affine transform, block
        # other scans of a Grand Prize scroll conservatively.
        if (
            self.block_all_other_scans_of_reserved_scrolls
            and volume_id is not None
            and volume_id != reg.volume_id
        ):
            raise LeakageViolationError(
                f"Training blocked: scroll {scroll!r} volume {volume_id!r} differs from "
                f"listed Grand Prize volume {reg.volume_id!r}; without verified cross-scan "
                f"registration, other scans of reserved scrolls are conservatively blocked."
            )

        margin = self.safety_margin_voxels + int(extra_margin_voxels)
        if reg.overlaps_z_interval(z0, z1, margin_voxels=margin):
            raise LeakageViolationError(
                f"Training blocked: {reg.scroll} ({reg.volume_id}) bbox z=[{z0:.1f}, {z1:.1f}) "
                f"overlaps reserved highest-z third z>={reg.z_reserved_start} "
                f"(effective guard cutoff z>={reg.z_reserved_start - margin} with margin={margin})."
            )

    def assert_training_points_allowed(
        self,
        scroll: str,
        points_zyx: Iterable[Sequence[float]],
        *,
        volume_id: str | None = None,
        crop_half_side: int = 128,
    ) -> int:
        """Validate an iterable of [z, y, x] level-0 points (e.g. stos scribbles).

        Returns the count of verified points; raises LeakageViolationError on the first
        point whose surrounding crop of radius ``crop_half_side`` plus safety margin
        could touch a reserved region.
        """
        norm_s = _norm_scroll(scroll)
        if norm_s in self._holdout_scrolls:
            raise LeakageViolationError(
                f"Training blocked: scroll {scroll!r} is a locked cross-scroll holdout."
            )
        reg = self.lookup(scroll, volume_id)
        count = 0
        margin = self.safety_margin_voxels + int(crop_half_side)
        for pt in points_zyx:
            if len(pt) != 3:
                raise ValueError(f"Expected 3D point [z, y, x], got {pt!r}")
            z = float(pt[0])
            count += 1
            if reg is not None:
                if (
                    self.block_all_other_scans_of_reserved_scrolls
                    and volume_id is not None
                    and volume_id != reg.volume_id
                ):
                    raise LeakageViolationError(
                        f"Training blocked: alternate scan {volume_id!r} for reserved scroll {scroll!r}."
                    )
                if reg.contains_z(z, margin_voxels=margin):
                    raise LeakageViolationError(
                        f"Training blocked: {reg.scroll} point z={z:.1f} within "
                        f"{margin} voxels of reserved z>={reg.z_reserved_start}."
                    )
        return count

    def audit_manifest(self, manifest_entries: Sequence[Mapping[str, object]]) -> dict[str, object]:
        """Audit a multi-scroll training manifest before launching GPU compute."""
        audited = []
        for entry in manifest_entries:
            scroll = str(entry["scroll"])
            vol_id = entry.get("volume_id")
            vol_id_str = str(vol_id) if vol_id is not None else None
            if "bbox_zyx" in entry and entry["bbox_zyx"] is not None:
                self.assert_training_bbox_allowed(
                    scroll,
                    entry["bbox_zyx"],  # type: ignore[arg-type]
                    volume_id=vol_id_str,
                )
            if "points_zyx" in entry and entry["points_zyx"] is not None:
                n_pts = self.assert_training_points_allowed(
                    scroll,
                    entry["points_zyx"],  # type: ignore[arg-type]
                    volume_id=vol_id_str,
                )
            else:
                # Still enforce holdout scroll check even when only scroll name is declared.
                if _norm_scroll(scroll) in self._holdout_scrolls:
                    raise LeakageViolationError(
                        f"Training blocked: scroll {scroll!r} is a locked cross-scroll holdout."
                    )
                n_pts = 0
            reg = self.lookup(scroll, vol_id_str)
            audited.append({
                "scroll": scroll,
                "volume_id": vol_id_str,
                "is_grand_prize_scroll": reg is not None,
                "safe_z_max": (reg.z_reserved_start - self.safety_margin_voxels) if reg else None,
                "points_checked": n_pts,
            })
        return {
            "status": "PASS",
            "safety_margin_voxels": self.safety_margin_voxels,
            "holdout_scrolls": sorted(self._holdout_scrolls),
            "entries": audited,
        }
