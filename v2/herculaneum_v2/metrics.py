"""Gate 3: Fixed Multi-Dimensional Evaluation Metrics for Herculaneum 2.0.

Implements exact, dependency-free ranking metrics plus Vesuvius-specific
diagnostics:
- Equal-parent AP and ROC-AUC (preserving one-class regions transparently)
- Blank-papyrus False Positive Rate (FPR) at fixed thresholds or fixed recall
- 3D Recto-slab vs. adjacent-sheet anti-bleed localization ratio
- Forward vs. reverse depth-order asymmetry (anti-hallucination check)
- Separate per-stream loss weights (eliminating mixed-batch BCE gradient dilution)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Exact Average Precision (area under precision-recall step curve).

    Returns ``None`` on one-class inputs so single-class regions are preserved
    explicitly rather than fabricated or dropped.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have identical length")
    if not scores:
        return None
    positives = sum(1 for y in labels if y > 0)
    if positives == 0 or positives == len(labels):
        return None

    # Sort descending by score; handle ties conservatively by grouping equal scores.
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        s_val = pairs[i][0]
        while j < n and pairs[j][0] == s_val:
            if pairs[j][1] > 0:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Exact ROC-AUC via midrank Mann-Whitney U statistic. Returns None if one-class."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have identical length")
    n_pos = sum(1 for y in labels if y > 0)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    indexed = sorted(enumerate(scores), key=lambda x: x[1])
    ranks = [0.0] * len(scores)
    i = 0
    n = len(indexed)
    while i < n:
        j = i
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        # 1-based average rank for ties
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(labels) if y > 0)
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def binary_cross_entropy(
    probs: Sequence[float], labels: Sequence[int], *, eps: float = 1e-7
) -> float | None:
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have identical length")
    if not probs:
        return None
    total = 0.0
    for p, y in zip(probs, labels):
        pc = min(max(float(p), eps), 1.0 - eps)
        total += -(math.log(pc) if y > 0 else math.log(1.0 - pc))
    return total / len(probs)


def blank_papyrus_fpr(scores: Sequence[float], *, threshold: float = 0.5) -> float:
    """Fraction of known blank-papyrus pixels/voxels falsely marked >= threshold."""
    if not scores:
        raise ValueError("scores must be non-empty")
    return sum(1 for s in scores if float(s) >= threshold) / len(scores)


def fpr_at_fixed_recall(
    positive_scores: Sequence[float],
    negative_scores: Sequence[float],
    *,
    target_recall: float = 0.5,
) -> tuple[float, float]:
    """Compute (threshold, negative_fpr) achieving >= target_recall on positives."""
    if not positive_scores or not negative_scores:
        raise ValueError("Both positive_scores and negative_scores must be non-empty")
    if not (0.0 < target_recall <= 1.0):
        raise ValueError("target_recall must be in (0, 1]")
    pos_sorted = sorted((float(s) for s in positive_scores), reverse=True)
    idx = min(len(pos_sorted) - 1, max(0, math.ceil(target_recall * len(pos_sorted)) - 1))
    thresh = pos_sorted[idx]
    fpr = sum(1 for s in negative_scores if float(s) >= thresh) / len(negative_scores)
    return thresh, fpr


def anti_bleed_ratio(
    recto_scores: Sequence[float],
    neighbor_sheet_scores: Sequence[float],
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Quantify 3D sheet localization: mean ink energy on recto vs adjacent wrap.

    Higher ``recto_to_neighbor_ratio`` and lower ``bleed_fraction`` indicate
    tighter single-sheet localization (directly aligned with the 3D Ink Prize).
    """
    if not recto_scores or not neighbor_sheet_scores:
        raise ValueError("Both recto_scores and neighbor_sheet_scores must be non-empty")
    r_mean = sum(float(x) for x in recto_scores) / len(recto_scores)
    n_mean = sum(float(x) for x in neighbor_sheet_scores) / len(neighbor_sheet_scores)
    return {
        "recto_mean": r_mean,
        "neighbor_mean": n_mean,
        "recto_to_neighbor_ratio": (r_mean + eps) / (n_mean + eps),
        "bleed_fraction": n_mean / (r_mean + n_mean + eps),
    }


def direction_asymmetry(
    forward_scores: Sequence[float],
    reverse_scores: Sequence[float],
    *,
    top_fraction: float = 0.05,
) -> dict[str, float]:
    """Measure forward vs reverse z-order divergence on top predicted strokes.

    Real carbon ink sits on one physical face (recto), so genuine detections
    typically exhibit strong directional asymmetry (cf. Reader V3 reverse check),
    whereas symmetric texture artifacts respond similarly in both directions.
    """
    if len(forward_scores) != len(reverse_scores) or not forward_scores:
        raise ValueError("forward_scores and reverse_scores must be equal and non-empty")
    n = len(forward_scores)
    k = max(1, int(round(n * top_fraction)))
    fwd_top_idx = sorted(range(n), key=lambda i: forward_scores[i], reverse=True)[:k]
    rev_top_idx = sorted(range(n), key=lambda i: reverse_scores[i], reverse=True)[:k]
    fwd_top_mean = sum(forward_scores[i] for i in fwd_top_idx) / k
    rev_at_fwd_top = sum(reverse_scores[i] for i in fwd_top_idx) / k
    rev_top_mean = sum(reverse_scores[i] for i in rev_top_idx) / k
    fwd_at_rev_top = sum(forward_scores[i] for i in rev_top_idx) / k
    mad = sum(abs(a - b) for a, b in zip(forward_scores, reverse_scores)) / n
    return {
        "mad": mad,
        "fwd_top_mean": fwd_top_mean,
        "rev_at_fwd_top": rev_at_fwd_top,
        "fwd_dominance_gap": fwd_top_mean - rev_at_fwd_top,
        "rev_dominance_gap": rev_top_mean - fwd_at_rev_top,
        "max_direction_gap": max(
            fwd_top_mean - rev_at_fwd_top, rev_top_mean - fwd_at_rev_top
        ),
    }


@dataclass(frozen=True)
class RegionEval:
    parent_scroll: str
    region_id: str
    n_pixels: int
    n_positives: int
    ap: float | None
    auc: float | None
    bce: float | None
    mean_prob: float
    fpr_at_05: float | None

    @property
    def one_class(self) -> bool:
        return self.n_positives == 0 or self.n_positives == self.n_pixels


def evaluate_region(
    parent_scroll: str,
    region_id: str,
    probs: Sequence[float],
    labels: Sequence[int],
) -> RegionEval:
    n = len(probs)
    pos = sum(1 for y in labels if y > 0)
    neg_probs = [p for p, y in zip(probs, labels) if y <= 0]
    return RegionEval(
        parent_scroll=parent_scroll,
        region_id=region_id,
        n_pixels=n,
        n_positives=pos,
        ap=average_precision(probs, labels),
        auc=roc_auc(probs, labels),
        bce=binary_cross_entropy(probs, labels),
        mean_prob=(sum(probs) / n) if n else 0.0,
        fpr_at_05=blank_papyrus_fpr(neg_probs, threshold=0.5) if neg_probs else None,
    )


def equal_parent_summary(regions: Sequence[RegionEval]) -> dict[str, object]:
    """Aggregate metrics giving each physical parent scroll equal weight.

    Preserves one-class regions explicitly in counts and negative-response stats.
    """
    by_parent: dict[str, list[RegionEval]] = {}
    for r in regions:
        by_parent.setdefault(r.parent_scroll, []).append(r)

    per_parent: dict[str, dict[str, object]] = {}
    parent_aps: list[float] = []
    parent_aucs: list[float] = []
    parent_bces: list[float] = []
    parent_fprs: list[float] = []

    for parent, items in sorted(by_parent.items()):
        aps = [r.ap for r in items if r.ap is not None]
        aucs = [r.auc for r in items if r.auc is not None]
        bces = [r.bce for r in items if r.bce is not None]
        fprs = [r.fpr_at_05 for r in items if r.fpr_at_05 is not None]
        mean_ap = sum(aps) / len(aps) if aps else None
        mean_auc = sum(aucs) / len(aucs) if aucs else None
        mean_bce = sum(bces) / len(bces) if bces else None
        mean_fpr = sum(fprs) / len(fprs) if fprs else None
        if mean_ap is not None:
            parent_aps.append(mean_ap)
        if mean_auc is not None:
            parent_aucs.append(mean_auc)
        if mean_bce is not None:
            parent_bces.append(mean_bce)
        if mean_fpr is not None:
            parent_fprs.append(mean_fpr)
        per_parent[parent] = {
            "n_regions": len(items),
            "n_one_class_regions": sum(1 for r in items if r.one_class),
            "mean_ap": mean_ap,
            "mean_auc": mean_auc,
            "mean_bce": mean_bce,
            "mean_fpr_at_05": mean_fpr,
        }

    return {
        "n_parents": len(per_parent),
        "n_regions_total": len(regions),
        "n_one_class_total": sum(1 for r in regions if r.one_class),
        "equal_parent_ap": sum(parent_aps) / len(parent_aps) if parent_aps else None,
        "equal_parent_auc": sum(parent_aucs) / len(parent_aucs) if parent_aucs else None,
        "equal_parent_bce": sum(parent_bces) / len(parent_bces) if parent_bces else None,
        "equal_parent_fpr_at_05": sum(parent_fprs) / len(parent_fprs) if parent_fprs else None,
        "per_parent": per_parent,
    }


def per_stream_loss_weights(
    stream_supervised_counts: Mapping[str, int],
    stream_coefficients: Mapping[str, float],
) -> dict[str, float]:
    """Compute per-voxel loss multipliers that prevent mixed-batch BCE dilution.

    Carries forward the key mathematical finding from native-training-preflight:
    when combining sparse human scribbles and dense pseudo-labels in one step,
    each active stream is normalized by its own supervised voxel count before
    applying its fixed stream coefficient.
    """
    active = {
        name: (int(count), float(stream_coefficients[name]))
        for name, count in stream_supervised_counts.items()
        if int(count) > 0
    }
    if not active:
        raise ValueError("At least one stream must have > 0 supervised elements")
    coeff_sum = sum(c for _, c in active.values())
    if coeff_sum <= 0.0:
        raise ValueError("Active stream coefficients must sum to > 0")
    return {
        name: (coeff / coeff_sum) / float(count)
        for name, (count, coeff) in active.items()
    }
