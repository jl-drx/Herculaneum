"""Verified December 2026 ScrollPrize catalog, S3 URLs, and Hugging Face model pins.

All volume IDs, shapes, voxel spacings, and asset flags below were verified
against live ``ScrollPrize/villa`` ``prizeEligibility.json`` and
``vesuvius-challenge-open-data`` ``metadata.min.json`` + ``0/.zarray`` on 2026-12-06.
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from typing import Any

from .colab_runtime import fetch_s3_bytes_safe

S3_PUBLIC_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
S3_METADATA_URL = S3_PUBLIC_ROOT + "metadata.min.json"


@dataclass(frozen=True)
class ModelPin:
    name: str
    repo_id: str
    filename: str
    role: str
    native_spacing_um: str
    prize_3d_ink_allowed: bool


# Verified live on Hugging Face API (2026-12-06)
FRONTIER_MODELS: dict[str, ModelPin] = {
    "stos": ModelPin(
        name="stos",
        repo_id="scrollprize/stos",
        filename="stos-25.57m-linear-fs4.pt",
        role="3D volumetric ink baseline (direct raw CT, no mesh)",
        native_spacing_um="2.4-9.6",
        prize_3d_ink_allowed=True,
    ),
    "dinovol_8um": ModelPin(
        name="dinovol_8um",
        repo_id="scrollprize/dinovol_8um_ps192_102126",
        filename="teacher_step_640000.pt",
        role="3D SSL CT foundation backbone (8 um, 192^3)",
        native_spacing_um="8.0-9.6",
        prize_3d_ink_allowed=True,  # ScrollPrize/villa PR #2836 explicit exception
    ),
    "dinovol_9p6um": ModelPin(
        name="dinovol_9p6um",
        repo_id="scrollprize/dinovol_ps8_9.6um_101626",
        filename="teacher_305k.pt",
        role="3D SSL CT foundation backbone (9.6 um, patch 8)",
        native_spacing_um="8.6-9.6",
        prize_3d_ink_allowed=True,  # ScrollPrize/villa PR #2836 explicit exception
    ),
    "dinovol_g256": ModelPin(
        name="dinovol_g256",
        repo_id="scrollprize/g256_compassrope_qknorm_step_781000",
        filename="g256_compass_qknorm_checkpoint_step_781000.pt",
        role="3D SSL CT foundation backbone (256^3 compass-RoPE QK-norm)",
        native_spacing_um="8.0-9.6",
        prize_3d_ink_allowed=True,
    ),
    "reader_v4": ModelPin(
        name="reader_v4",
        repo_id="domenicor046/reader-v4",
        filename="reader-v4.pth",
        role="SOTA 2D-render 9um ink detector (384px tiles, Nov 28 2026)",
        native_spacing_um="8.6-9.6",
        prize_3d_ink_allowed=False,  # Surface-render model; Track A / consensus teacher
    ),
    "argus_v3": ModelPin(
        name="argus_v3",
        repo_id="ruiconte/argus-v3",
        filename="argus-v3.pth",
        role="Complementary SOTA 9um ink detector (384px tiles, Nov 18 2026)",
        native_spacing_um="8.6-9.6",
        prize_3d_ink_allowed=False,
    ),
    "reader_v3": ModelPin(
        name="reader_v3",
        repo_id="domenicor046/reader-v3",
        filename="reader-v3.pth",
        role="Proven 384px low-FPR 9um ink detector (5.5% blank FPR)",
        native_spacing_um="8.6-9.6",
        prize_3d_ink_allowed=False,
    ),
    "reader_v3_3d": ModelPin(
        name="reader_v3_3d",
        repo_id="Pygosceles/3D-Reader-V3",
        filename="reader_v3_depth_head.safetensors",
        role="Sheet-localized depth-head fine-tune of Reader V3",
        native_spacing_um="8.6-9.6",
        prize_3d_ink_allowed=False,
    ),
}


@dataclass(frozen=True)
class ScrollTarget:
    scroll: str
    volume_id: str
    grand_prize_2027: bool
    first_letters_2027: bool
    pixel_size_um: float
    energy_keV: float
    shape_zyx: tuple[int, int, int]
    has_lasagna: bool
    has_umbilicus: bool
    public_segments: int
    notes: str = ""

    @property
    def reserved_z_start(self) -> int | None:
        return (2 * self.shape_zyx[0]) // 3 if self.grand_prize_2027 else None


# Live verified December 6, 2026 target catalog (all 17 First Letters + 13 Grand Prize volumes)
TARGET_SCROLLS: tuple[ScrollTarget, ...] = (
    # Freshly uploaded Nov 2026 scans (zero public segments yet — top Track A 3D triage priority!)
    ScrollTarget("PHerc0268", "20251110183117", True, True, 8.640, 116.0, (14833, 12145, 12145), True, False, 0, "Fresh Nov 10 scan; lasagna+normals ready; 0 public segments"),
    ScrollTarget("PHerc0483B", "20251124083638", False, True, 8.640, 116.0, (11880, 8343, 8343), False, False, 0, "Fresh Nov 24 scan; not in GP top-z reserve; 0 public segments"),
    # Prioritized intact scrolls with lasagna + umbilicus ready on S3
    ScrollTarget("PHerc0800", "20250521135224", True, True, 8.640, 116.0, (24298, 9867, 9867), True, True, 6, "6 public segments already scanned by reader-v4/argus-v3; search unsegmented wraps via 3D ink"),
    ScrollTarget("PHerc0125", "20250821151825", True, True, 9.362, 113.0, (20840, 8387, 8387), True, True, 0, "Lasagna + umbilicus + surface pred ready; 0 public segments"),
    ScrollTarget("PHerc0358", "20250821151737", True, True, 9.362, 113.0, (14744, 7783, 7783), True, True, 0, "Lasagna + umbilicus ready; 0 public segments"),
    ScrollTarget("PHerc0813", "20250821151723", True, True, 9.362, 113.0, (16993, 7947, 7947), True, True, 0, "Lasagna + umbilicus ready; 0 public segments"),
    ScrollTarget("PHerc0826", "20250821151701", True, True, 9.362, 113.0, (16920, 8169, 8169), True, True, 0, "Lasagna + umbilicus ready; 0 public segments"),
    ScrollTarget("PHerc1203", "20250820131727", True, True, 9.362, 113.0, (18977, 6844, 6844), True, True, 0, "Lasagna + umbilicus ready; 0 public segments"),
    ScrollTarget("PHerc1218", "20250521120456", True, True, 8.640, 116.0, (23247, 7593, 7593), True, True, 0, "Lasagna + umbilicus ready; 0 public segments"),
    ScrollTarget("PHerc1545", "20250821151648", True, True, 9.362, 113.0, (20961, 7506, 7506), True, True, 0, "Lasagna + umbilicus ready; 0 public segments"),
    ScrollTarget("PHerc0191", "20250821151635", True, True, 9.362, 113.0, (18977, 8387, 8387), True, False, 0, "Lasagna ready; 0 public segments"),
    ScrollTarget("PHerc0257", "20250821151750", True, True, 9.362, 113.0, (18872, 8388, 8388), True, False, 0, "Lasagna ready; 0 public segments"),
    # First Letters only (non-Grand-Prize volumes — no top-z 3D Ink Prize reserve!)
    ScrollTarget("PHerc0175A", "20250521115057", False, True, 8.640, 116.0, (12748, 9363, 9363), False, False, 0, "First Letters eligible; 0 public segments"),
    ScrollTarget("PHerc0175B", "20250521125822", False, True, 8.640, 116.0, (15897, 9613, 9613), False, False, 0, "First Letters eligible; 0 public segments"),
    ScrollTarget("PHerc0483A", "20250521140913", False, True, 8.640, 116.0, (15898, 8849, 8849), False, False, 0, "First Letters eligible; 0 public segments"),
    ScrollTarget("PHerc0490A", "20250521151210", False, True, 8.640, 116.0, (11698, 9101, 9101), False, False, 0, "First Letters eligible; 0 public segments"),
    ScrollTarget("PHerc0490B", "20250521151215", False, True, 8.640, 116.0, (10648, 8343, 8343), False, False, 0, "First Letters eligible; 0 public segments"),
    # Grand Prize only (First Letters already won; great dev/eval references strictly outside top-z third!)
    ScrollTarget("PHerc0211", "20250821151803", True, False, 9.362, 113.0, (19416, 7948, 7948), False, False, 1, "First Letters won Nov 2026; top-z third reserved for 3D Ink Prize"),
    ScrollTarget("PHerc1447", "20250521151220", True, False, 8.640, 116.0, (24297, 8343, 8343), True, False, 18, "18 public segments + human ink refs; top-z third reserved for 3D Ink Prize"),
)


def fetch_live_scroll_assets(scroll: str, volume_id: str) -> dict[str, Any]:
    """Fetch live S3 URLs for a scroll's OME-Zarr, surface predictions, and segments."""
    raw = fetch_s3_bytes_safe(S3_METADATA_URL)
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    meta = json.loads(raw.decode("utf-8"))["samples"]
    sample = meta.get(scroll)
    if sample is None:
        raise KeyError(f"Scroll {scroll!r} not found in live S3 metadata")
    vol = sample.get("volumes", {}).get(volume_id)
    if vol is None:
        raise KeyError(f"Volume {volume_id!r} not found under scroll {scroll!r}")

    assets: dict[str, list[str]] = {}
    for item in vol.get("data", []):
        t = item.get("type", "unknown")
        origins = item.get("origins", [])
        if origins and origins[0].get("path"):
            assets.setdefault(t, []).append(S3_PUBLIC_ROOT + origins[0]["path"])

    segments = []
    for seg_id, seg_obj in sample.get("segments", {}).items():
        seg_assets: dict[str, list[str]] = {}
        for item in seg_obj.get("data", []):
            t = item.get("type", "unknown")
            origins = item.get("origins", [])
            if origins and origins[0].get("path"):
                seg_assets.setdefault(t, []).append(S3_PUBLIC_ROOT + origins[0]["path"])
        segments.append({
            "segment_id": seg_id,
            "long_id": seg_obj.get("long_id", seg_id),
            "assets": seg_assets,
        })

    return {
        "scroll": scroll,
        "volume_id": volume_id,
        "properties": vol.get("properties", {}),
        "volume_assets": assets,
        "segments": segments,
    }
