"""Herculaneum 2.0 — Frontier Vesuvius Challenge ML Package (Colab GPU-first)."""

from .leakage_guard import (
    ALLOWED_DINOVOL_REPOS,
    GRAND_PRIZE_2027_VOLUMES,
    LeakageGuard,
    LeakageViolationError,
    ReservedRegion,
)

__all__ = [
    "ALLOWED_DINOVOL_REPOS",
    "GRAND_PRIZE_2027_VOLUMES",
    "LeakageGuard",
    "LeakageViolationError",
    "ReservedRegion",
]
