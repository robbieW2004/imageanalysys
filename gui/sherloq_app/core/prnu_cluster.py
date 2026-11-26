"""Blind grouping of images by source camera using sensor noise (PRNU).

No labels are needed: every image yields a noise residual, every pair of
compatible images is compared with PCE, and images are grouped by average
linkage clustering on those scores.

Design choices:

* Only a centred square crop of each residual is used. PRNU is tied to the
  sensor pixel grid, so centred crops of two full frames from the same camera
  stay aligned while memory and time stay bounded.
* Two images are comparable only if they have the same resolution, or the
  same resolution rotated by 90 degrees (portrait/landscape). Different
  resolutions from one camera are usually rescaled or cropped by the camera,
  which breaks pixel alignment, so they are never linked.
* Average linkage (the mean PCE between all members of two groups must exceed
  the threshold) is used instead of single linkage so that one spurious high
  score cannot chain two cameras together.

This module has no Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from gui.sherloq_app.core import prnu

DEFAULT_CROP = 1024
INCOMPARABLE = -1e9


@dataclass
class Signature:
    """Spectrum of a centred residual crop plus the source image shape."""

    shape: tuple[int, int]
    spectrum: np.ndarray  # rfft2 of the cleaned residual crop, complex64
    size: int  # side of the square crop


@dataclass
class ClusterResult:
    labels: list[int]  # cluster id per input, -1 for unreadable files
    clusters: list[list[int]]  # indices per cluster, largest first
    similarity: np.ndarray  # pairwise PCE, INCOMPARABLE where not comparable
    errors: dict[int, str] = field(default_factory=dict)

    def cluster_stats(self, members: list[int]) -> tuple[float, float]:
        """(mean, min) pairwise PCE inside a cluster; (nan, nan) for singletons."""
        if len(members) < 2:
            return float("nan"), float("nan")
        sub = self.similarity[np.ix_(members, members)]
        vals = sub[np.triu_indices(len(members), 1)]
        return float(vals.mean()), float(vals.min())


def _center_crop(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape
    y, x = (h - size) // 2, (w - size) // 2
    return a[y : y + size, x : x + size]


def signature(gray: np.ndarray, crop: int = DEFAULT_CROP) -> Signature:
    """Residual signature of a gray image (0..255, sensor orientation)."""
    gray = np.asarray(gray, np.float32)
    size = int(min(crop, *gray.shape))
    # compute the residual on a slightly larger crop to avoid border effects
    margin = 16
    big = _center_crop(gray, min(size + 2 * margin, *gray.shape))
    res = prnu.noise_residual(big)
    res = _center_crop(res, size)
    res = prnu.wiener_dft(prnu.zero_mean(res)).astype(np.float64)
    res -= res.mean()
    spectrum = np.fft.rfft2(res).astype(np.complex64)
    return Signature(tuple(gray.shape), spectrum, size)


def _pce_from_spectra(fa: np.ndarray, fb: np.ndarray, size: int) -> float:
    xc = np.fft.irfft2(fa * np.conj(fb), s=(size, size))
    peak = xc[0, 0]
    r = prnu._PEAK_EXCLUSION // 2
    mask = np.ones(xc.shape, bool)
    idx = np.arange(-r, r + 1) % size
    mask[np.ix_(idx, idx)] = False
    energy = np.mean(xc[mask] ** 2)
    return 0.0 if energy <= 0 else float(np.sign(peak) * peak * peak / energy)


def _rot_spectrum(sig: Signature, k: int) -> np.ndarray:
    """Spectrum of the residual crop rotated by k*90 degrees."""
    res = np.fft.irfft2(sig.spectrum, s=(sig.size, sig.size))
    return np.fft.rfft2(np.rot90(res, k)).astype(np.complex64)


def similarity(a: Signature, b: Signature) -> float:
    """PCE between two signatures, INCOMPARABLE if resolutions differ."""
    if a.size != b.size:
        return INCOMPARABLE
    if a.shape == b.shape:
        return _pce_from_spectra(a.spectrum, b.spectrum, a.size)
    if a.shape == b.shape[::-1]:
        return max(
            _pce_from_spectra(a.spectrum, _rot_spectrum(b, k), a.size) for k in (1, 3)
        )
    return INCOMPARABLE


def average_linkage(sim: np.ndarray, threshold: float) -> list[list[int]]:
    """Merge groups while the mean pairwise similarity between them exceeds threshold."""
    n = sim.shape[0]
    groups: list[list[int] | None] = [[i] for i in range(n)]
    total = sim.astype(np.float64).copy()  # sum of similarities between groups
    np.fill_diagonal(total, -np.inf)
    sizes = np.ones(n)
    alive = np.ones(n, bool)
    while alive.sum() > 1:
        avg = total / np.outer(sizes, sizes)
        avg[~alive, :] = -np.inf
        avg[:, ~alive] = -np.inf
        i, j = np.unravel_index(np.argmax(avg), avg.shape)
        if avg[i, j] <= threshold:
            break
        groups[i] = groups[i] + groups[j]
        groups[j] = None
        total[i, :] += total[j, :]
        total[:, i] += total[:, j]
        total[i, i] = -np.inf
        sizes[i] += sizes[j]
        alive[j] = False
    out = [sorted(g) for g in groups if g is not None]
    return sorted(out, key=lambda g: (-len(g), g[0]))


def cluster_images(
    loader: Callable[[int], np.ndarray],
    count: int,
    threshold: float = prnu.PCE_THRESHOLD,
    crop: int = DEFAULT_CROP,
    progress: Callable[[int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> ClusterResult | None:
    """Cluster ``count`` images returned by ``loader(i)`` (gray, 0..255).

    ``progress(percent, message)`` and ``cancelled()`` are optional hooks for
    a UI. Returns None if cancelled.
    """
    progress = progress or (lambda p, m: None)
    cancelled = cancelled or (lambda: False)
    sigs: list[Signature | None] = []
    errors: dict[int, str] = {}
    for i in range(count):
        if cancelled():
            return None
        progress(int(50 * (i + 1) / max(count, 1)), f"Residual {i + 1}/{count}")
        try:
            sigs.append(signature(loader(i), crop))
        except Exception as e:  # unreadable file, keep going
            sigs.append(None)
            errors[i] = str(e)

    valid = [i for i, s in enumerate(sigs) if s is not None]
    sim = np.full((count, count), INCOMPARABLE)
    pairs = [(a, b) for k, a in enumerate(valid) for b in valid[k + 1 :]]
    for p, (a, b) in enumerate(pairs):
        if cancelled():
            return None
        if p % 50 == 0:
            progress(50 + int(48 * p / max(len(pairs), 1)), f"Comparing pair {p + 1}/{len(pairs)}")
        sim[a, b] = sim[b, a] = similarity(sigs[a], sigs[b])

    sub = sim[np.ix_(valid, valid)]
    groups = [[valid[i] for i in g] for g in average_linkage(sub, threshold)]
    labels = [-1] * count
    for cid, g in enumerate(groups):
        for i in g:
            labels[i] = cid
    progress(100, f"{len(groups)} group(s) from {len(valid)} image(s)")
    return ClusterResult(labels, groups, sim, errors)
