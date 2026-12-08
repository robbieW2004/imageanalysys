"""Resampling traces.

A resampled (scaled or rotated) image has pixels that are linear
combinations of their neighbours in a periodic pattern. The EM algorithm of
A. C. Popescu and H. Farid ("Exposing digital forgeries by detecting traces
of re-sampling", IEEE Trans. Signal Processing 53(2), 2005) fits one linear
predictor to the whole image and gives every pixel the posterior probability
that it follows that predictor; the Fourier transform of this probability map
shows peaks for a resampled region.

The predictor has only 8 (3x3) or 24 (5x5) coefficients, so it is fitted on
a random sample of at most ``sample`` pixels; the probability map is then
computed for every pixel with one filtering pass.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np


def _offsets(radius: int) -> list[tuple[int, int]]:
    n = 2 * radius + 1
    return [(dy, dx) for dy in range(n) for dx in range(n) if (dy, dx) != (radius, radius)]


def probability_map(
    image: np.ndarray,
    radius: int = 1,
    sigma: float = 0.005,
    d: float = 0.1,
    max_iter: int = 100,
    tol: float = 0.01,
    sample: int = 1 << 20,
    seed: int | None = 0,
) -> np.ndarray:
    """Posterior probability that each interior pixel is a linear combination
    of its (2 * radius + 1)^2 - 1 neighbours; float32, shape (h - 2r, w - 2r).

    ``image`` is gray, scaled to [0, 1]. ``sigma`` is the initial residual
    variance and ``d`` the density of the outlier model."""
    img = np.asarray(image, np.float64)
    h, w = img.shape
    r = radius
    ih, iw = h - 2 * r, w - 2 * r
    if ih <= 0 or iw <= 0:
        return np.zeros((max(ih, 0), max(iw, 0)), np.float32)
    rng = np.random.default_rng(seed)
    offsets = _offsets(r)
    m = ih * iw
    # with replacement: a choice without it permutes all m positions first
    idx = np.sort(rng.integers(0, m, sample)) if m > sample else slice(None)
    F = np.stack([img[dy : dy + ih, dx : dx + iw].ravel()[idx] for dy, dx in offsets], axis=1)
    f = img[r : r + ih, r : r + iw].ravel()[idx]
    a = rng.random(len(offsets))
    a /= a.sum()
    s = sigma
    a_used, s_used = a, s
    for _ in range(max_iter):
        a_used, s_used = a, s
        res = f - F @ a
        g = np.exp(-(res * res) / max(s, 1e-12))
        wt = g / (g + d)
        s = float((wt * res * res).sum() / max(wt.sum(), 1e-12))
        Fw = F * (wt * wt)[:, None]
        try:
            a2 = np.linalg.solve(Fw.T @ F, Fw.T @ f)
        except np.linalg.LinAlgError:
            a2 = np.linalg.lstsq(Fw.T @ F, Fw.T @ f, rcond=None)[0]
        if np.linalg.norm(a - a2) < tol:
            break
        a = a2
    kernel = np.zeros((2 * r + 1, 2 * r + 1))
    for (dy, dx), c in zip(offsets, a_used):
        kernel[dy, dx] = c
    pred = cv.filter2D(img, cv.CV_64F, kernel, borderType=cv.BORDER_REFLECT_101)
    # in place: a 48 MP photo makes 384 MB per float64 temporary
    g = np.subtract(img[r : r + ih, r : r + iw], pred[r : r + ih, r : r + iw])
    del pred
    np.square(g, out=g)
    g *= -1 / max(s_used, 1e-12)
    np.exp(g, out=g)
    return (g / (g + d)).astype(np.float32)


def _radius(shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    cy, cx = rows // 2, cols // 2
    top = np.sqrt(cy**2 + cx**2)
    i, j = np.ogrid[:rows, :cols]
    return np.sqrt((i - cy) ** 2 + (j - cx) ** 2) / max(top, 1e-12) * np.sqrt(2)


def rotation_invariant_window(shape: tuple[int, int]) -> np.ndarray:
    """1 inside 3/4 of the normalized radius, a raised cosine down to 0 at sqrt(2)."""
    r = _radius(shape)
    taper = 0.5 + 0.5 * np.cos(np.pi * (r - 0.75) / (np.sqrt(2) - 0.75))
    return np.where(r < 0.75, 1.0, np.where(r <= np.sqrt(2), taper, 0.0))


def high_pass(shape: tuple[int, int]) -> np.ndarray:
    """Raised cosine rising from 0 at the centre to 1 at radius sqrt(2)."""
    r = _radius(shape)
    return np.where(r <= np.sqrt(2), 0.5 - 0.5 * np.cos(np.pi * r / np.sqrt(2)), 0.0)
