"""Whole-query rank fusion and the photo-score cutoff used in the report."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from numpy.typing import ArrayLike, NDArray

MARGIN = 0.07730356355254125
PHOTO_WEIGHT = 0.60
OFFSET = 30


@dataclass(frozen=True)
class Ranking:
    """Row indices are zero-based. Scores are in input order, not rank order."""

    order: NDArray[np.intp]
    scores: NDArray[np.float64]
    k: int

    @property
    def selected(self) -> NDArray[np.intp]:
        """Rows returned to the shopper, in display order."""
        return self.order[: self.k]


def _scores(values: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Scores must be a finite one-dimensional array")
    return a


def cutoff(photo: ArrayLike, margin: float = MARGIN) -> int:
    """Count photo scores at most one margin below the best, including ties."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("The margin must be finite and non-negative")
    s = _scores(photo)
    return int(np.count_nonzero(s.max() - s <= margin)) if s.size else 0


def positions(order: NDArray[np.intp]) -> NDArray[np.intp]:
    """Convert a permutation of row indices to one-based ranks for each row."""
    result = np.empty(len(order), dtype=np.intp)
    result[order] = np.arange(1, len(order) + 1)
    return result


def fuse(photo_rank: ArrayLike, joint_rank: ArrayLike, weight: float = PHOTO_WEIGHT):
    """Fuse two permutations of 1..n. Resolve equal fusion scores by photo rank."""
    r, t = np.asarray(photo_rank), np.asarray(joint_rank)
    if not 0 <= weight <= 1:
        raise ValueError("Photo weight must be in [0, 1]")
    if r.ndim != 1 or t.shape != r.shape:
        raise ValueError("Rankings must have the same one-dimensional shape")
    for values in (r, t):
        if values.size and (
            values.dtype.kind not in "iu"
            or values.min() != 1
            or values.max() != len(values)
            or not np.all(np.bincount(values.astype(np.intp))[1:] == 1)
        ):
            raise ValueError("Each ranking must be a permutation of 1..n")
    # Match the written coefficients (e.g. 0.7 and 0.3) even at floating-point ties.
    joint_weight = float(Decimal(1) - Decimal(str(float(weight))))
    scores = weight / (OFFSET + r) + joint_weight / (OFFSET + t)
    return np.lexsort((r, -scores)), scores


def rank(
    photo: ArrayLike, joint: ArrayLike, *, margin: float = MARGIN, weight: float = PHOTO_WEIGHT
) -> Ranking:
    """Rank the same candidate rows twice. Use photo gaps only to choose K.

    Supply cosine similarities in catalogue order. For equal photo scores use
    input order. For equal joint scores use photo rank as the secondary key.
    """
    return rank_with_components(photo, joint, margin=margin, weight=weight)[0]


def rank_with_components(
    photo: ArrayLike, joint: ArrayLike, *, margin: float = MARGIN, weight: float = PHOTO_WEIGHT
) -> tuple[Ranking, NDArray[np.intp], NDArray[np.intp]]:
    """Keep both input ranks for the interactive product details."""
    image, mixed = _scores(photo), _scores(joint)
    if image.shape != mixed.shape:
        raise ValueError("Each candidate needs both photo and joint scores")
    image_order = np.argsort(-image, kind="stable")
    mixed_order = image_order[np.argsort(-mixed[image_order], kind="stable")]
    photo_rank, joint_rank = positions(image_order), positions(mixed_order)
    order, scores = fuse(photo_rank, joint_rank, weight)
    return Ranking(order, scores, cutoff(image, margin)), photo_rank, joint_rank
