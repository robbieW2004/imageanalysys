"""Pixel and image level metrics for score maps."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

MAX_PIXELS = 200_000


def _sample(score: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    s, m = score.ravel(), mask.ravel().astype(bool)
    if s.size > MAX_PIXELS:
        idx = rng.choice(s.size, MAX_PIXELS, replace=False)
        s, m = s[idx], m[idx]
    return s, m


def pixel_auc(score: np.ndarray, mask: np.ndarray, seed: int = 0) -> float | None:
    """ROC AUC of the map against the mask (0.5 = chance). None if the mask is one class."""
    s, m = _sample(score, mask, np.random.default_rng(seed))
    if m.all() or not m.any():
        return None
    return float(roc_auc_score(m, s))


def best_f1(score: np.ndarray, mask: np.ndarray, seed: int = 0) -> float | None:
    """Highest F1 over all thresholds of this one map.

    This is the "oracle threshold" F1 common in the literature. It is
    optimistic: a real analyst does not know the best threshold per image.
    """
    s, m = _sample(score, mask, np.random.default_rng(seed))
    if not m.any():
        return None
    p, r, _ = precision_recall_curve(m, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(f.max())


def image_auc(forged: list[float], pristine: list[float]) -> float | None:
    """ROC AUC of image scores, forged versus pristine."""
    if not forged or not pristine:
        return None
    y = np.r_[np.ones(len(forged)), np.zeros(len(pristine))]
    return float(roc_auc_score(y, np.r_[forged, pristine]))
