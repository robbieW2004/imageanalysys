"""Dense copy-move detection: every pixel matched, clones found as smooth offset fields.

Keypoint detectors (the Copy-Move Forgery tool) only look at corners and
blobs, so they miss clones of smooth or weakly textured content, small
clones, and the patches copied to hide an object. This module matches every
pixel instead, following the dense field approach of D. Cozzolino,
G. Poggi and L. Verdoliva, "Efficient Dense-Field Copy-Move Forgery
Detection", IEEE TIFS 10(11), 2015:

1. Features: magnitudes of the Zernike moments (orders 0 to 5) of the disk
   around every pixel. They do not change when the disk is rotated, so a
   rotated clone keeps its features.
2. Matching: an approximate nearest neighbour field by PatchMatch, every
   pixel looking for the most similar disk at least a minimum distance away.
   The search uses random sampling, propagation from neighbours with a first
   order (linear) prediction of the offset, so rotated clones whose offset
   changes across the region propagate too, and hashing of the leading
   principal components of the features to seed far matches.
3. Verification: a copied region has an offset field that is smooth (a
   constant shift, or an affine field for a rotated or scaled clone), while
   genuine content matches noise. The field is median filtered and fitted by
   an affine model over small windows (dense linear fitting); pixels with a
   small fitting error, enough texture and a region of minimum size are
   detections. Both the copy and its source are found, and paired.

The search, hashing and thresholds are this tool's own implementation of the
paper's principle. Limits: the features are not scale invariant (resized
clones beyond about 5% are missed); repeated structures (tiles, windows,
fences, text) are real duplicates and will match; a clone of flat content
(sky, walls) has nothing to match on and is skipped.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import factorial

import cv2 as cv
import numpy as np
from scipy.ndimage import median_filter

RADIUS = 8  # disk radius of the features
STRIDE = 2  # every second pixel looks for a match
ITERS = 8
MIN_SHIFT = 40  # a match must lie this many pixels away (at the working size)
TEXTURE = 2.0  # disk standard deviation below this is too flat to match
DETAIL = 1.0  # and so is a disk whose fine detail (above a 1.5 px blur) has less spread than this
FIT = 4  # dense linear fitting window radius, in grid steps
EPS = 30.0  # largest affine fitting error (squared pixels) of a copied region
MIN_AREA = 1000  # smallest region at 1 megapixel (scaled with the image area)
HASH_DIMS = 5
BUCKET = 1.0
SEEDS = 2
WORK_PIXELS = 1_500_000  # images are reduced to about this many pixels by default

_POOL = ThreadPoolExecutor(max_workers=os.cpu_count() or 1)
_ORDERS = [(n, m) for n in range(6) for m in range(n + 1) if (n - m) % 2 == 0]


def _gray(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 3:
        img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def zernike_kernels(radius: int = RADIUS) -> list[np.ndarray]:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float64)
    rho = np.hypot(xx, yy) / (radius + 0.5)
    theta = np.arctan2(yy, xx)
    inside = rho <= 1
    out = []
    for n, m in _ORDERS:
        r = np.zeros_like(rho)
        for s in range((n - m) // 2 + 1):
            c = (-1) ** s * factorial(n - s) / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s))
            r += c * rho ** (n - 2 * s)
        out.append(r * np.exp(-1j * m * theta) * inside * (n + 1) / inside.sum())
    return out


def features(gray: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """Rotation invariant Zernike moment magnitudes of the disk around every pixel, (h, w, 12)."""
    g = np.asarray(gray, np.float32)
    out = []
    for k in zernike_kernels(radius):
        re = cv.filter2D(g, cv.CV_32F, k.real.astype(np.float32), borderType=cv.BORDER_REFLECT)
        if np.abs(k.imag).max() > 0:
            im = cv.filter2D(g, cv.CV_32F, k.imag.astype(np.float32), borderType=cv.BORDER_REFLECT)
            out.append(cv.magnitude(re, im))
        else:
            out.append(np.abs(re))
    return np.stack(out, -1)


def _local_sd(a: np.ndarray, radius: int) -> np.ndarray:
    k = (2 * radius + 1,) * 2
    return np.sqrt(np.maximum(cv.blur(a * a, k) - cv.blur(a, k) ** 2, 0))


def texture(gray: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """Disks with enough content to match: contrast and fine detail. Smooth
    gradients (a glow around the sun, vignetting) have contrast but no
    detail, and their symmetry matches by nature."""
    g = np.asarray(gray, np.float32)
    detail = _local_sd(g - cv.GaussianBlur(g, (0, 0), 1.5), radius)
    return (_local_sd(g, radius) > TEXTURE) & (detail > DETAIL)


def patchmatch(F, valid, min_shift, stride=STRIDE, iters=ITERS, seed=0):
    """Offset (oy, ox) and squared feature distance of the best match of every
    grid pixel, on the grid of every ``stride``-th pixel."""
    rng = np.random.default_rng(seed)
    h, w, c = F.shape
    ff = np.ascontiguousarray(F.reshape(-1, c))
    vf = valid.ravel()
    qy, qx = np.mgrid[0:h:stride, 0:w:stride].astype(np.int32)
    gh, gw = qy.shape
    qy, qx = qy.ravel(), qx.ravel()
    q = ff[qy * w + qx]
    n = qy.size
    cuts = np.linspace(0, n, 4 * (os.cpu_count() or 1) + 1).astype(int)
    d2 = min_shift * min_shift

    def part(a, b, oy, ox):
        ty = qy[a:b] + oy[a:b]
        tx = qx[a:b] + ox[a:b]
        ok = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
        ok &= oy[a:b].astype(np.int64) ** 2 + ox[a:b].astype(np.int64) ** 2 >= d2
        t = np.where(ok, ty * w + tx, 0)
        ok &= vf[t]
        d = np.take(ff, t, axis=0)
        d -= q[a:b]
        e = np.einsum("ij,ij->i", d, d)
        e[~ok] = np.inf
        return e

    def cost(oy, ox):
        return np.concatenate(list(_POOL.map(lambda k: part(cuts[k], cuts[k + 1], oy, ox), range(len(cuts) - 1))))

    oy = rng.integers(0, h, n, dtype=np.int32) - qy
    ox = rng.integers(0, w, n, dtype=np.int32) - qx
    best = cost(oy, ox)

    def attempt(cy, cx):
        e = cost(cy, cx)
        b = e < best
        oy[b] = cy[b]
        ox[b] = cx[b]
        best[b] = e[b]

    # hashing on the leading principal components of the features
    targets = np.flatnonzero(vf)
    if targets.size > 1:
        sample = ff[targets[:: max(1, targets.size // 20000)]]
        mu = sample.mean(0)
        basis = np.linalg.svd(sample - mu, full_matrices=False)[2][:HASH_DIMS]
        pt = (ff[targets] - mu) @ basis.T
        pq = (q - mu) @ basis.T

    def seeds():
        if targets.size <= 1:
            return
        shift = rng.random(basis.shape[0]) * BUCKET

        def key(z):
            k = np.floor((z + shift) / BUCKET).astype(np.int64)
            out = np.zeros(len(z), np.int64)
            for j in range(k.shape[1]):
                out = out * 4096 + (k[:, j] & 4095)
            return out

        kt = key(pt)
        kq = key(pq)
        order = np.argsort(kt, kind="stable")
        ks = kt[order]
        lo = np.searchsorted(ks, kq, "left")
        cnt = np.searchsorted(ks, kq, "right") - lo
        none = cnt == 0
        for _ in range(SEEDS):
            pick = np.minimum(lo + (rng.random(n) * np.maximum(cnt, 1)).astype(np.int64), len(order) - 1)
            t = targets[order[pick]]
            cy = (t // w - qy).astype(np.int32)
            cx = (t % w - qx).astype(np.int32)
            cy[none] = oy[none]
            cx[none] = ox[none]
            attempt(cy, cx)

    def grid(a):
        return a.reshape(gh, gw)

    def mirror():
        # a match p -> t offers the grid pixel nearest t the way back
        ok = np.isfinite(best)
        gy = np.clip(np.rint((qy + oy) / stride).astype(np.int64), 0, gh - 1)
        gx = np.clip(np.rint((qx + ox) / stride).astype(np.int64), 0, gw - 1)
        g = (gy * gw + gx)[ok]
        cy = oy.copy()
        cx = ox.copy()
        cy[g] = qy[ok] - qy[g]
        cx[g] = qx[ok] - qx[g]
        attempt(cy, cx)

    for _ in range(iters):
        seeds()
        mirror()
        for step in (1, 3, 9):
            for ax, s in ((0, step), (0, -step), (1, step), (1, -step)):
                y1 = np.roll(grid(oy), s, ax)
                x1 = np.roll(grid(ox), s, ax)
                attempt(y1.ravel().copy(), x1.ravel().copy())
                if step == 1:  # first order prediction: follows rotated and scaled fields
                    y2 = np.roll(grid(oy), 2 * s, ax)
                    x2 = np.roll(grid(ox), 2 * s, ax)
                    attempt((2 * y1 - y2).ravel(), (2 * x1 - x2).ravel())
        r = max(h, w)
        while r >= 1:
            attempt(oy + rng.integers(-r, r + 1, n, dtype=np.int32), ox + rng.integers(-r, r + 1, n, dtype=np.int32))
            r //= 2
    return grid(oy), grid(ox), grid(best)


def fit_error(oy: np.ndarray, ox: np.ndarray, radius: int = FIT) -> np.ndarray:
    """Mean squared error of an affine fit of the offset field over every
    (2 radius + 1)^2 window (dense linear fitting)."""
    h, w = oy.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    k = (2 * radius + 1,) * 2

    def box(a):
        return cv.boxFilter(a, cv.CV_64F, k, normalize=True, borderType=cv.BORDER_REFLECT)

    y, x = yy / 100, xx / 100  # keep the normal equations well conditioned
    m1, my, mx = box(np.ones_like(y)), box(y), box(x)
    myy, mxy, mxx = box(y * y), box(x * y), box(x * x)
    a = np.stack(
        [np.stack([m1, my, mx], -1), np.stack([my, myy, mxy], -1), np.stack([mx, mxy, mxx], -1)], -2
    )
    ainv = np.linalg.pinv(a)
    res = np.zeros((h, w))
    for o in (oy.astype(np.float64), ox.astype(np.float64)):
        b = np.stack([box(o), box(y * o), box(x * o)], -1)
        coef = np.einsum("hwij,hwj->hwi", ainv, b)
        res += box(o * o) - np.einsum("hwi,hwi->hw", coef, b)
    return np.maximum(res, 0)


@dataclass
class Pair:
    region: int  # label of the region
    partner: int  # label of the region it matches (may be itself for overlapping clones)
    area: float  # share of the image
    shift: tuple[float, float]  # median offset (dy, dx) in original image pixels
    angle: float  # rotation of the copy in degrees
    scale: float
    box: tuple[int, int, int, int]  # x, y, w, h in original image pixels

    @property
    def self_match(self) -> bool:
        """The region matches itself shifted: a repeating pattern (windows,
        tiles, text, railings) or a clone moved by less than its own size."""
        return self.partner == self.region


@dataclass
class CopyMove:
    factor: float  # working size / original size
    shape: tuple[int, int]  # original image size
    labels: np.ndarray  # detected regions on the grid (0 = none)
    oy: np.ndarray
    ox: np.ndarray
    cost: np.ndarray
    error: np.ndarray
    valid: np.ndarray  # grid pixels with enough texture
    pairs: list[Pair] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return any(not p.self_match for p in self.pairs)

    def copied_share(self) -> float:
        """Image share of the regions that match a separate region."""
        return float(sum(p.area for p in self.pairs if not p.self_match))

    def mask(self) -> np.ndarray:
        """Detected pixels at the original size."""
        m = (self.labels > 0).astype(np.uint8)
        return cv.resize(m, (self.shape[1], self.shape[0]), interpolation=cv.INTER_NEAREST).astype(bool)

    def label_image(self) -> np.ndarray:
        return cv.resize(self.labels.astype(np.uint16), (self.shape[1], self.shape[0]), interpolation=cv.INTER_NEAREST)

    def summary(self) -> str:
        if self.factor < 1:
            size = f"Analysed at {self.factor * 100:.0f}% size. "
        else:
            size = ""
        flat = 1 - float(self.valid.mean()) if self.valid.size else 1.0
        texture_note = f"{flat * 100:.0f}% of the image is too flat to match. "
        if not self.pairs:
            return size + texture_note + "<b>No copied regions found.</b>"
        seen = set()
        lines, repeats = [], []
        for p in self.pairs:
            key = tuple(sorted((p.region, p.partner)))
            if key in seen:
                continue
            seen.add(key)
            dy, dx = p.shift
            rot = f", rotated {abs(p.angle):.0f}°" if abs(p.angle) >= 3 else ""
            sc = f", scaled {p.scale:.2f}" if abs(p.scale - 1) >= 0.03 else ""
            if p.self_match:
                repeats.append(f"region {p.region}: {p.area * 100:.2f}% of the image, period {np.hypot(dx, dy):.0f} px")
            else:
                lines.append(
                    f"region {key[0]} ↔ {key[1]}: {p.area * 100:.2f}% of the image, shift {np.hypot(dx, dy):.0f} px{rot}{sc}"
                )
        out = size + texture_note
        out += f"<b>{len(lines)} copied pair(s)</b>" + (":<br>" + "<br>".join(lines) if lines else ".")
        if repeats:
            out += (
                f"<br>{len(repeats)} self-matching region(s), usually a repeating pattern (windows, tiles, text, "
                "railings), sometimes a clone moved by less than its own size:<br>" + "<br>".join(repeats)
            )
        return out


def _affine(py, px, ty, tx):
    """Least squares affine map (py, px) -> (ty, tx); returns angle (deg) and scale."""
    a = np.stack([px, py, np.ones_like(px)], 1)
    sol, *_ = np.linalg.lstsq(a, np.stack([tx, ty], 1), rcond=None)
    m = sol[:2].T  # [[dtx/dx, dtx/dy], [dty/dx, dty/dy]]
    angle = np.degrees(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))
    scale = float(np.sqrt(abs(np.linalg.det(m))))
    return float(angle), scale


def analyse(image: np.ndarray, work_pixels: int | None = WORK_PIXELS, min_shift: int = MIN_SHIFT, seed: int = 0) -> CopyMove:
    gray = _gray(image)
    shape = gray.shape
    factor = 1.0
    if work_pixels and gray.size > work_pixels:
        factor = (work_pixels / gray.size) ** 0.5
        gray = cv.resize(gray, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
    h, w = gray.shape
    gh, gw = (h + STRIDE - 1) // STRIDE, (w + STRIDE - 1) // STRIDE
    empty = np.zeros((gh, gw), np.int32)
    if min(h, w) < 4 * RADIUS + 2 or min_shift >= max(h, w):
        z = np.zeros((gh, gw))
        return CopyMove(factor, shape, empty, empty, empty, z, z, np.zeros((gh, gw), bool))
    F = features(gray)
    valid = texture(gray)
    oy, ox, cost = patchmatch(F, valid, min_shift, STRIDE, ITERS, seed)
    oy = median_filter(oy, size=5, mode="nearest")
    ox = median_filter(ox, size=5, mode="nearest")
    err = fit_error(oy, ox)
    gvalid = valid[::STRIDE, ::STRIDE]
    m = ((err < EPS) & gvalid & np.isfinite(cost)).astype(np.uint8)
    m = cv.medianBlur(m, 5)
    min_area = MIN_AREA * (h * w / 1e6) / STRIDE**2
    min_area = max(min_area, 150 / STRIDE**2)
    n, lab, stats, _ = cv.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv.CC_STAT_AREA] >= min_area
    # restore the region border the disk features and filters ate
    grow = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * (RADIUS // STRIDE) + 1,) * 2)
    lab = np.where(keep[lab], lab, 0).astype(np.int32)
    remap = np.zeros(n, np.int32)
    remap[np.flatnonzero(keep)] = np.arange(1, keep.sum() + 1)
    lab = remap[lab]
    grown = cv.dilate(lab.astype(np.uint16), grow) * ((lab == 0) & (cv.dilate((lab > 0).astype(np.uint8), grow) > 0))
    labels = np.where(lab > 0, lab, grown).astype(np.int32)

    pairs = []
    gy, gx = np.mgrid[0:gh, 0:gw]
    for r in range(1, int(lab.max()) + 1):
        sel = lab == r
        if not sel.any():
            continue
        py, px = gy[sel] * STRIDE, gx[sel] * STRIDE
        ty, tx = py + oy[sel], px + ox[sel]
        tyg = np.clip(ty // STRIDE, 0, gh - 1)
        txg = np.clip(tx // STRIDE, 0, gw - 1)
        hits = labels[tyg, txg]
        hits = hits[hits > 0]
        partner = int(np.bincount(hits).argmax()) if hits.size else r
        angle, scale = _affine(py.astype(float), px.astype(float), ty.astype(float), tx.astype(float))
        ys, xs = np.nonzero(labels == r)
        f = STRIDE / factor
        box = (int(xs.min() * f), int(ys.min() * f), int((xs.max() - xs.min() + 1) * f), int((ys.max() - ys.min() + 1) * f))
        pairs.append(
            Pair(
                r,
                partner,
                float((labels == r).sum() / labels.size),
                (float(np.median(oy[sel]) / factor), float(np.median(ox[sel]) / factor)),
                angle,
                scale,
                box,
            )
        )
    return CopyMove(factor, shape, labels, oy, ox, cost, err, gvalid, pairs)


def score_map(image: np.ndarray, **kw) -> np.ndarray:
    cm = analyse(image, **kw)
    return cm.mask().astype(np.float32)
