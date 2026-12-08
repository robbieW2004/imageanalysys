"""Dead, hot and stuck pixels.

Sensor defects sit at fixed positions, so they show up as isolated pixels
that disagree with all their neighbours at the same place in every photo a
camera takes (G. L. Friedman, "The trustworthy digital camera", 1993, used
them for identification; Z. J. Geradts et al., "Methods for identification
of images acquired with digital cameras", SPIE 4232, 2001). This module

* finds isolated outliers: the difference to the 3x3 median of the
  neighbours is large compared with the local variation around them;
* repairs them with that median;
* tests whether two images share defects more often than chance: with
  ``n_a`` and ``n_b`` defects scattered over ``N`` positions, the number that
  coincide within a tolerance window of ``w`` positions is about Poisson with
  mean ``n_a * n_b * w / N``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class Defect:
    y: int
    x: int
    channel: int  # BGR index of the strongest deviation, 3 = luma
    kind: str  # "hot" (brighter) or "dead" (darker)
    delta: float  # value minus neighbour median, in levels
    z: float  # delta over the local spread of the neighbours


_RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
_OFFSETS = [(dy, dx) for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)]


def _neighbour_stats(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and spread (largest absolute deviation from it) of the 8 neighbours."""
    h, w = f.shape
    p = np.pad(f, 1, mode="reflect")
    nb = np.stack([p[dy : dy + h, dx : dx + w] for dy, dx in _OFFSETS])
    med = np.median(nb, axis=0)
    spread = np.abs(nb - med).max(axis=0)
    return med, spread


def _outliers(f: np.ndarray, min_delta: float, min_z: float):
    """Positions, deltas and z scores of the pixels that pass the outlier test.

    The exact statistics need the median of 8 neighbours, which is slow over a
    whole photo. A pixel inside the [min, max] range of its neighbours has
    |delta| <= spread, so z < 1: for ``min_z >= 1`` only pixels outside that
    range (two cheap morphology passes) can qualify, and the median is taken
    for those alone."""
    if min_z < 1:
        med, spread = _neighbour_stats(f)
        delta = f - med
        z = np.abs(delta) / (spread + 2.0)
        ys, xs = np.nonzero((np.abs(delta) >= min_delta) & (z >= min_z))
        return ys, xs, delta[ys, xs], z[ys, xs]
    hi = cv.dilate(f, _RING, borderType=cv.BORDER_REFLECT_101)
    lo = cv.erode(f, _RING, borderType=cv.BORDER_REFLECT_101)
    pre = ((f > hi) & (f - lo >= min_delta)) | ((f < lo) & (hi - f >= min_delta))
    ys, xs = np.nonzero(pre)
    if ys.size == 0:
        return ys, xs, np.zeros(0, np.float32), np.zeros(0, np.float32)
    p = np.pad(f, 1, mode="reflect")
    nb = np.stack([p[ys + dy, xs + dx] for dy, dx in _OFFSETS])
    med = np.median(nb, axis=0)
    spread = np.abs(nb - med).max(axis=0)
    delta = f[ys, xs] - med
    z = np.abs(delta) / (spread + 2.0)
    keep = (np.abs(delta) >= min_delta) & (z >= min_z)
    return ys[keep], xs[keep], delta[keep], z[keep]


def _planes(image: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Colour channels plus luma (index 3): JPEG keeps a defect's brightness at
    full resolution but averages its colour over 2x2 pixels."""
    if image.ndim == 2:
        return [(3, image.astype(np.float32))]
    planes = [(c, image[..., c].astype(np.float32)) for c in range(image.shape[2])]
    planes.append((3, cv.cvtColor(image, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)))
    return planes


def find(image: np.ndarray, min_delta: float = 16.0, min_z: float = 2.0, max_count: int = 500) -> list[Defect]:
    """Isolated pixels that differ from all their neighbours.

    A candidate must differ from the median of its 8 neighbours by at least
    ``min_delta`` levels and by ``min_z`` times the largest deviation among
    those neighbours (plus 2 levels for noise), and be the only such pixel in
    its 3x3 window, so edges, text and fine texture do not qualify."""
    found: dict[tuple[int, int], Defect] = {}
    for c, f in _planes(image):
        ys, xs, delta, z = _outliers(f, min_delta, min_z)
        if ys.size == 0:
            continue
        # isolated: no other candidate in the 3x3 window
        cand = np.zeros(f.shape, np.uint8)
        cand[ys, xs] = 1
        crowd = cv.boxFilter(cand, -1, (3, 3), normalize=False, borderType=cv.BORDER_CONSTANT)
        alone = crowd[ys, xs] <= 1
        for y, x, dv, zv in zip(ys[alone], xs[alone], delta[alone], z[alone]):
            d = Defect(int(y), int(x), c, "hot" if dv > 0 else "dead", float(dv), float(zv))
            old = found.get((d.y, d.x))
            if old is None or d.z > old.z:
                found[(d.y, d.x)] = d
    out = sorted(found.values(), key=lambda d: -d.z)
    return out[:max_count]


def repair(image: np.ndarray, defects: list[Defect]) -> np.ndarray:
    """Replace every channel of each defect with its neighbour median."""
    out = image.copy()
    img = out if out.ndim == 3 else out[..., None]
    for d in defects:
        y0, y1 = max(0, d.y - 1), min(img.shape[0], d.y + 2)
        x0, x1 = max(0, d.x - 1), min(img.shape[1], d.x + 2)
        win = img[y0:y1, x0:x1].reshape(-1, img.shape[2]).astype(np.float32)
        centre = (d.y - y0) * (x1 - x0) + (d.x - x0)
        nb = np.delete(win, centre, axis=0)
        img[d.y, d.x] = np.median(nb, axis=0).round().astype(img.dtype)
    return out


def _poisson_sf(k: int, mu: float) -> float:
    """P(X >= k) for X ~ Poisson(mu)."""
    if k <= 0:
        return 1.0
    term = math.exp(-mu)
    cdf = term
    for i in range(1, k):
        term *= mu / i
        cdf += term
    return max(0.0, 1.0 - cdf)


@dataclass
class Match:
    shared: list[tuple[int, int]]  # positions in the first image with a defect in the second
    n_a: int
    n_b: int
    expected: float  # shared count expected by chance
    p_value: float


def match(a: list[Defect], b: list[Defect], shape: tuple[int, int], tolerance: int = 0) -> Match:
    """Defects of ``a`` with one of ``b`` within ``tolerance`` pixels, and the
    chance of that many coincidences between unrelated images."""
    pos_b = {(d.y, d.x) for d in b}
    shared = []
    for d in a:
        hit = any(
            (d.y + dy, d.x + dx) in pos_b
            for dy in range(-tolerance, tolerance + 1)
            for dx in range(-tolerance, tolerance + 1)
        )
        if hit:
            shared.append((d.y, d.x))
    window = (2 * tolerance + 1) ** 2
    n = shape[0] * shape[1]
    mu = len(a) * len(b) * window / max(n, 1)
    return Match(shared, len(a), len(b), mu, _poisson_sf(len(shared), mu))


def overlay(image: np.ndarray, defects: list[Defect], radius: int = 6) -> np.ndarray:
    """BGR copy of the image with hot defects circled red, dead ones blue."""
    out = image.copy() if image.ndim == 3 else cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    r = max(radius, int(round(max(out.shape[:2]) / 200)))
    for d in defects:
        colour = (40, 40, 255) if d.kind == "hot" else (255, 120, 40)
        cv.circle(out, (d.x, d.y), r, colour, 1, cv.LINE_AA)
    return out


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def compare_folder(
    defects: list[Defect],
    shape: tuple[int, int],
    folder: str,
    tolerance: int = 1,
    progress=None,
    min_delta: float = 16.0,
    min_z: float = 2.0,
):
    """Match ``defects`` against every same sized image in ``folder``.

    Returns ``[(path, Match)]`` sorted by p value; images of another size are
    skipped because a crop or resize moves every defect."""
    import os

    names = sorted(n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in IMAGE_EXTS)
    out = []
    for i, name in enumerate(names):
        if progress is not None:
            progress(i, len(names))
        path = os.path.join(folder, name)
        img = cv.imread(path, cv.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[:2] != tuple(shape):
            continue
        out.append((path, match(defects, find(img, min_delta, min_z), shape, tolerance)))
    return sorted(out, key=lambda t: t[1].p_value)
