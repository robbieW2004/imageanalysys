"""Blur and sharpness consistency: defocus and sharpening halos measured at every edge.

A pasted object keeps the focus and the processing of the photo it came from,
and a retoucher often blurs a seam or sharpens what was pasted. Two edge
measurements expose both:

* Defocus (Zhuo and Sim, 2011): an edge blurred by a Gaussian of width s
  loses gradient when blurred again by s0; the ratio R of the gradient
  magnitudes before and after gives s = s0 / sqrt(R^2 - 1). The ratio is
  converted with a table computed for discrete step edges, so it reads in
  pixels on the sampled image (a perfectly sharp sampled edge reads about 0.5).
* Sharpening overshoot (after Cao, Zhao and Ni): unsharp masking adds a
  bright rim on the bright side of an edge and a dark rim on the dark side.
  The profile across each edge is sampled, and the rims are measured against
  the plateaus further out, relative to the edge contrast.

Both are collected per cell (median over the cell's edge pixels), cells
without edges take the weighted mean of measured cells nearby, and every cell
is compared with the median of a wide window around it (21 x 21 cells). Depth of field changes defocus
legitimately and smoothly; a splice changes it abruptly at the outline of an
object. Cameras sharpen the whole image; a locally sharpened or locally
blurred region stands out from its neighbours.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import generic_filter

SIGMA0 = 1.0
MAX_SIGMA = 6.0
CELL = 32
MIN_EDGES = 12  # edge pixels a cell needs for a measurement
MIN_CONTRAST = 0.06  # edge step (0..1) below which edges are noise
BLUR_FLOOR = 0.12  # log units: one cell's blur width is not known better than about 12%
SHARP_FLOOR = 0.015  # rim height as a share of the edge step
REF_RADIUS = 10  # cells: the reference is the median of a 21 x 21 cell window (672 px)
OFFSETS = np.arange(1, 8, dtype=np.float32)


def _grad(img: np.ndarray) -> np.ndarray:
    gx = cv.Sobel(img, cv.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv.Sobel(img, cv.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return gx, gy


def _ratio_table():
    """Gradient ratio at the centre of a sampled step edge for blur widths 0..MAX_SIGMA (same operators as the image)."""
    n = 129
    x = np.arange(n, dtype=np.float32) - n // 2 + 0.5  # edge between two samples, worst case for sharp edges
    sig = np.concatenate([[0.0], np.geomspace(0.15, MAX_SIGMA, 80)])
    ratios = []
    for s in sig:
        if s == 0:
            row = (x > 0).astype(np.float32)
        else:
            from scipy.special import erf

            row = (0.5 * (1 + erf(x / (s * np.sqrt(2))))).astype(np.float32)
        img = np.repeat(row[None, :], 9, axis=0)
        gx, _ = _grad(img)
        gx1, _ = _grad(cv.GaussianBlur(img, (0, 0), SIGMA0, borderType=cv.BORDER_REPLICATE))
        c = n // 2
        a, b = np.abs(gx[4, c - 1 : c + 1]).max(), np.abs(gx1[4, c - 1 : c + 1]).max()
        ratios.append(a / b)
    r = np.array(ratios)
    order = np.argsort(r)
    return r[order], sig[order]


R_TABLE, S_TABLE = _ratio_table()


@dataclass
class BlurResult:
    sigma: np.ndarray  # per cell median blur width in pixels (nan without edges)
    overshoot: np.ndarray  # per cell median rim height relative to the edge step (nan without edges)
    blur_z: np.ndarray  # per cell |log blur - surroundings| in robust units (filled where no edges)
    sharp_z: np.ndarray  # per cell overshoot - surroundings in robust units (signed: + sharper)
    edges: np.ndarray  # bool map of the edge pixels used
    edge_sigma: np.ndarray  # blur width at each used edge pixel (0 elsewhere)
    cell: int
    global_sigma: float
    global_overshoot: float

    def summary(self) -> str:
        ok = np.isfinite(self.sigma)
        n = int(ok.sum())
        if n == 0:
            return "<b>Too few edges</b> to measure blur."
        hb = int((self.blur_z > 4).sum())
        hs = int((np.abs(self.sharp_z) > 4).sum())
        return (
            f"Edges measured in {n} of {self.sigma.size} cells ({self.cell} px). Typical edge blur "
            f"{self.global_sigma:.2f} px, sharpening rim {100 * self.global_overshoot:.1f}% of the edge step "
            "(unsharpened camera output: about 0 to 5%, sharpened: 5 to 20%). "
            f"{hb} cell(s) blurred differently from their surroundings, {hs} with different sharpening (over 4 robust units). "
            "Depth of field changes blur smoothly over a scene; look for a change that follows the outline of one object."
        )


def edge_measurements(gray: np.ndarray):
    """Edge pixels with their blur width (pixels) and sharpening overshoot."""
    img = gray.astype(np.float32) / (255.0 if gray.dtype == np.uint8 else 1.0)
    u8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    smooth = cv.GaussianBlur(u8, (0, 0), 1.0)
    v = float(np.median(smooth))
    edges = cv.Canny(smooth, int(max(10, 0.66 * v * 0.5)), int(min(255, max(30, 1.33 * v * 0.5)))) > 0
    gx, gy = _grad(img)
    m = np.hypot(gx, gy)
    gx1, gy1 = _grad(cv.GaussianBlur(img, (0, 0), SIGMA0, borderType=cv.BORDER_REFLECT))
    m1 = np.hypot(gx1, gy1)
    ys, xs = np.nonzero(edges)
    keep = m[ys, xs] > 1e-3
    ys, xs = ys[keep], xs[keep]
    nx, ny = gx[ys, xs] / m[ys, xs], gy[ys, xs] / m[ys, xs]
    # profile across the edge, towards the bright side for positive offsets
    t = np.concatenate([-OFFSETS[::-1], OFFSETS])
    mapx = (xs[:, None] + t[None, :] * nx[:, None]).astype(np.float32)
    mapy = (ys[:, None] + t[None, :] * ny[:, None]).astype(np.float32)
    prof = np.empty(mapx.shape, np.float32)
    for a in range(0, len(mapx), 30000):  # remap takes at most 32767 rows
        prof[a : a + 30000] = cv.remap(img, mapx[a : a + 30000], mapy[a : a + 30000], cv.INTER_LINEAR,
                                       borderMode=cv.BORDER_REFLECT)
    k = len(OFFSETS)
    dark, bright = prof[:, :k][:, ::-1], prof[:, k:]  # index 0 is offset 1 on both sides
    hi = np.median(bright[:, 3:], axis=1)
    lo = np.median(dark[:, 3:], axis=1)
    step = hi - lo
    # the gradient peak must sit on this pixel (edge centre) and the step must be clean
    good = (step > MIN_CONTRAST) & (np.abs(bright[:, 3:] - hi[:, None]).max(axis=1) < 0.25 * step) & (
        np.abs(dark[:, 3:] - lo[:, None]).max(axis=1) < 0.25 * step
    )
    over = (np.maximum(bright[:, :3].max(axis=1) - hi, 0) + np.maximum(lo - dark[:, :3].min(axis=1), 0)) / (2 * step + 1e-6)
    r = m[ys, xs] / np.maximum(m1[ys, xs], 1e-6)
    sigma = np.interp(r, R_TABLE, S_TABLE, left=MAX_SIGMA, right=0.0)
    return ys[good], xs[good], sigma[good], over[good]


def _cells(values, ys, xs, shape, cell):
    gh, gw = (shape[0] + cell - 1) // cell, (shape[1] + cell - 1) // cell
    idx = (ys // cell) * gw + xs // cell
    order = np.argsort(idx, kind="stable")
    idx, values = idx[order], values[order]
    out = np.full(gh * gw, np.nan, np.float32)
    starts = np.searchsorted(idx, np.arange(gh * gw))
    ends = np.searchsorted(idx, np.arange(gh * gw), side="right")
    for i in np.nonzero(ends - starts >= MIN_EDGES)[0]:
        out[i] = np.median(values[starts[i] : ends[i]])
    return out.reshape(gh, gw)


def fill(grid: np.ndarray, spread: float = 1.5) -> np.ndarray:
    """Cells without edges take the Gaussian weighted mean of the measured cells near them (nan when none is near)."""
    ok = np.isfinite(grid).astype(np.float32)
    g = np.nan_to_num(grid).astype(np.float32)
    num = cv.GaussianBlur(g * ok, (0, 0), spread)
    den = cv.GaussianBlur(ok, (0, 0), spread)
    near = np.where(den > 0.05, num / np.maximum(den, 1e-6), np.nan)
    return np.where(ok > 0, grid, near).astype(np.float32)


def _neighbour_z(grid: np.ndarray, floor: float, radius: int = REF_RADIUS) -> np.ndarray:
    """Each cell against the median of the cells around it, in robust units of the image, never finer than
    ``floor`` (the measurement noise of one cell). Signed; 0 where nothing was measured."""
    local = generic_filter(grid, lambda v: np.nanmedian(v) if np.isfinite(v).sum() >= 4 else np.nan,
                           size=2 * radius + 1, mode="constant", cval=np.nan)
    d = grid - local
    fin = d[np.isfinite(d)]
    if len(fin) < 8:
        return np.zeros_like(grid)
    mad = max(1.4826 * float(np.median(np.abs(fin - np.median(fin)))), floor)
    z = d / mad
    z[~np.isfinite(z)] = 0
    return z.astype(np.float32)


def analyse(image: np.ndarray, cell: int = CELL) -> BlurResult:
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    ys, xs, sig, over = edge_measurements(gray)
    sgrid = _cells(sig, ys, xs, gray.shape, cell)
    ogrid = _cells(over, ys, xs, gray.shape, cell)
    edges = np.zeros(gray.shape, bool)
    edges[ys, xs] = True
    es = np.zeros(gray.shape, np.float32)
    es[ys, xs] = sig
    bz = np.abs(_neighbour_z(fill(np.log(np.maximum(sgrid, 0.3))), BLUR_FLOOR))
    sz = _neighbour_z(fill(ogrid), SHARP_FLOOR)
    return BlurResult(
        sgrid, ogrid, bz, sz, edges, es, cell,
        float(np.median(sig)) if len(sig) else float("nan"),
        float(np.median(over)) if len(over) else float("nan"),
    )  # fmt: skip


def expand(grid: np.ndarray, shape, cell) -> np.ndarray:
    big = np.kron(np.nan_to_num(grid), np.ones((cell, cell), np.float32))
    return big[: shape[0], : shape[1]]
