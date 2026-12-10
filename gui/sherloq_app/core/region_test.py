"""Hypothesis test for a region the analyst suspects.

Question answered: is this region more suspicious, according to a tool, than
regions of the same shape elsewhere in the same image?

For each tool the score map is computed once. The statistic is the mean score
inside the region. The null distribution is the same statistic for the region's
shape translated to every position where it fits inside the image and does not
overlap the original region. The p value is the share of those positions that
score at least as high as the suspected region, with the usual +1 correction
so it is never zero:

    p = (1 + #{null >= observed}) / (1 + n)

This is a location rank, not an exact permutation test: neighbouring positions
are correlated, so the effective number of independent comparisons is smaller
than ``n``. The value still says what share of the image looks at least this
odd, which is the honest reading. ``n_independent`` counts how many disjoint
copies of the region's bounding box fit; p values far below
``1 / (n_independent + 1)`` mean "the most extreme place in the image", not a
probability that small. Detectors are combined with Bonferroni
(smallest p times the number of tools), which holds under any dependence
between tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
from scipy.signal import fftconvolve

MIN_POSITIONS = 20  # fewer non overlapping placements cannot give a useful p value


@dataclass
class RegionScore:
    detector: str
    observed: float  # mean score inside the region
    null_median: float  # median of the same statistic elsewhere
    p_value: float | None  # None when the region is too large to compare
    n_positions: int
    n_independent: int = 0  # disjoint placements of the bounding box that fit
    null: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    @property
    def ratio(self) -> float:
        """Observed mean relative to the typical mean elsewhere."""
        if self.null_median > 0:
            return float(self.observed / self.null_median)
        return float("nan") if self.observed <= 0 else float("inf")


def crop_mask(mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Mask cut to its bounding box, plus the box's top left corner (y, x)."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        raise ValueError("empty region")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return mask[y0:y1, x0:x1].astype(np.float64), int(y0), int(x0)


def translation_means(score: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Mean of ``score`` under the region's shape at every top left position.

    Returns the means (shape ``(H - h + 1, W - w + 1)`` for a ``h x w`` bounding
    box) and the original region's top left position in that array.
    """
    kernel, y0, x0 = crop_mask(mask)
    means = fftconvolve(score.astype(np.float64), kernel[::-1, ::-1], mode="valid") / kernel.sum()
    return means, y0, x0


def location_p_value(score: np.ndarray, mask: np.ndarray, stride: int = 1) -> RegionScore:
    """Rank the region's mean score against all non overlapping translations."""
    if score.shape != mask.shape:
        raise ValueError(f"score map {score.shape} and mask {mask.shape} differ in size")
    means, y0, x0 = translation_means(score, mask)
    kh, kw = score.shape[0] - means.shape[0] + 1, score.shape[1] - means.shape[1] + 1
    observed = float(means[y0, x0])
    yy, xx = np.mgrid[0 : means.shape[0] : stride, 0 : means.shape[1] : stride]
    keep = (np.abs(yy - y0) >= kh) | (np.abs(xx - x0) >= kw)  # bounding boxes do not overlap
    null = means[yy[keep], xx[keep]]
    n_ind = (score.shape[0] // kh) * (score.shape[1] // kw) - 1
    if len(null) < MIN_POSITIONS:
        return RegionScore("", observed, float("nan"), None, len(null), n_ind, null)
    p = (1 + int(np.count_nonzero(null >= observed - 1e-12 * abs(observed)))) / (1 + len(null))
    return RegionScore("", observed, float(np.median(null)), p, len(null), n_ind, null)


def bonferroni(p_values: Iterable[float | None]) -> float | None:
    ps = [p for p in p_values if p is not None]
    if not ps:
        return None
    return min(1.0, min(ps) * len(ps))


def region_test(
    image: np.ndarray,
    mask: np.ndarray,
    detectors: Iterable[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[RegionScore], dict[str, np.ndarray]]:
    """Run each detector once and rank the region against the rest of the image.

    ``detectors`` are names from ``gui.sherloq_app.bench.detectors.DETECTORS``.
    Returns the per tool results and the score maps (for display). A detector
    that fails is reported with ``p_value=None`` and the error as its name
    suffix, so one broken tool does not hide the others.
    """
    from gui.sherloq_app.bench.detectors import DETECTORS

    if detectors is None:  # every detector whose optional modules are installed
        from gui.sherloq_app import optional

        detectors = [n for n, d in DETECTORS.items() if not optional.missing(d.needs)]
    names = list(detectors)
    mask = np.asarray(mask, bool)
    results, maps = [], {}
    for name in names:
        if progress:
            progress(name)
        try:
            score, _ = DETECTORS[name].run(image)
        except Exception as e:  # noqa: BLE001, keep going with the other tools
            results.append(RegionScore(f"{name} (failed: {e})", float("nan"), float("nan"), None, 0))
            continue
        res = location_p_value(np.asarray(score, np.float64), mask)
        res.detector = name
        results.append(res)
        maps[name] = score
    return results, maps


def polygon_mask(shape: tuple[int, int], points: list[tuple[float, float]]) -> np.ndarray:
    """Filled polygon (image coordinates, x then y) as a bool mask."""
    import cv2 as cv

    out = np.zeros(shape, np.uint8)
    pts = np.round(np.asarray(points, np.float64)).astype(np.int32)
    cv.fillPoly(out, [pts], 1)
    return out.astype(bool)
