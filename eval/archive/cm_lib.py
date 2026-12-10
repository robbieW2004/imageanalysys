import time
from math import factorial

import cv2 as cv
import numpy as np

ORDERS = [(n, m) for n in range(6) for m in range(n + 1) if (n - m) % 2 == 0]


def zernike_kernels(radius):
    size = 2 * radius + 1
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    rho = np.hypot(xx, yy) / (radius + 0.5)
    theta = np.arctan2(yy, xx)
    inside = rho <= 1
    ks = []
    for n, m in ORDERS:
        R = np.zeros_like(rho)
        for s in range((n - m) // 2 + 1):
            c = (-1) ** s * factorial(n - s) / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s))
            R += c * rho ** (n - 2 * s)
        V = R * np.exp(-1j * m * theta) * inside * (n + 1) / inside.sum()
        ks.append(V)
    return ks


def features(gray, radius=8):
    g = gray.astype(np.float32)
    out = []
    for k in zernike_kernels(radius):
        re = cv.filter2D(g, cv.CV_32F, k.real.astype(np.float32), borderType=cv.BORDER_REFLECT)
        if np.abs(k.imag).max() > 0:
            im = cv.filter2D(g, cv.CV_32F, k.imag.astype(np.float32), borderType=cv.BORDER_REFLECT)
            out.append(np.sqrt(re * re + im * im))
        else:
            out.append(np.abs(re))
    return np.stack(out, -1)


def patchmatch(F, valid, dmin, iters=6, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    h, w, c = F.shape
    Ff = F.reshape(-1, c)
    yy, xx = np.mgrid[0:h, 0:w]
    yy = yy.astype(np.int32); xx = xx.astype(np.int32)

    def cost(oy, ox):
        ty = yy + oy; tx = xx + ox
        ok = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w) & (oy * oy + ox * ox >= dmin * dmin)
        tyc = np.clip(ty, 0, h - 1); txc = np.clip(tx, 0, w - 1)
        d = Ff[(tyc * w + txc).ravel()].reshape(h, w, c) - F
        e = np.einsum("ijk,ijk->ij", d, d)
        ok &= valid[tyc, txc]
        e[~ok] = np.inf
        return e

    def rand_off():
        ty = rng.integers(0, h, (h, w), dtype=np.int32)
        tx = rng.integers(0, w, (h, w), dtype=np.int32)
        return ty - yy, tx - xx

    oy, ox = rand_off()
    best = cost(oy, ox)

    def tryc(cy, cx):
        nonlocal oy, ox, best
        e = cost(cy, cx)
        better = e < best
        oy = np.where(better, cy, oy); ox = np.where(better, cx, ox); best = np.where(better, e, best)

    for it in range(iters):
        for step in (1, 4, 16):
            for ax, s in ((0, step), (0, -step), (1, step), (1, -step)):
                tryc(np.roll(oy, s, ax), np.roll(ox, s, ax))
        # mirror candidate
        ty = np.clip(yy + oy, 0, h - 1); tx = np.clip(xx + ox, 0, w - 1)
        my = np.zeros_like(oy); mx = np.zeros_like(ox)
        my[ty, tx] = -oy; mx[ty, tx] = -ox
        tryc(my, mx)
        r = max(h, w)
        while r >= 1:
            tryc(oy + rng.integers(-r, r + 1, (h, w), dtype=np.int32), ox + rng.integers(-r, r + 1, (h, w), dtype=np.int32))
            r //= 2
        tryc(*rand_off())
    return oy, ox, best


def dlf(oy, ox, radius=4):
    """Residual of an affine fit of the offset field over (2r+1)^2 windows."""
    h, w = oy.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    k = (2 * radius + 1,) * 2

    def box(a):
        return cv.boxFilter(a, cv.CV_64F, k, normalize=True, borderType=cv.BORDER_REFLECT)

    # local coordinates relative to centre: use global coords, fit includes intercept
    Y = yy / 100; X = xx / 100
    m1 = box(np.ones_like(Y)); my = box(Y); mx = box(X)
    myy = box(Y * Y); mxy = box(X * Y); mxx = box(X * X)
    A = np.stack([np.stack([m1, my, mx], -1), np.stack([my, myy, mxy], -1), np.stack([mx, mxy, mxx], -1)], -2)
    Ainv = np.linalg.pinv(A)
    res = np.zeros((h, w))
    for o in (oy.astype(np.float64), ox.astype(np.float64)):
        b = np.stack([box(o), box(Y * o), box(X * o)], -1)
        coef = np.einsum("hwij,hwj->hwi", Ainv, b)
        fitted2 = np.einsum("hwi,hwi->hw", coef, b)  # b . coef = projection energy
        res += box(o * o) - fitted2
    return np.maximum(res, 0)


def detect(img, radius=8, dmin=40, iters=6, eps=30.0, min_area=1000, tex=2.0, verbose=False):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t0 = time.time()
    F = features(gray, radius)
    sd = np.sqrt(np.maximum(cv.blur(gray.astype(np.float32) ** 2, (2 * radius + 1,) * 2) - cv.blur(gray.astype(np.float32), (2 * radius + 1,) * 2) ** 2, 0))
    valid = sd > tex
    t1 = time.time()
    oy, ox, best = patchmatch(F, valid, dmin, iters)
    t2 = time.time()
    r = dlf(oy, ox)
    t3 = time.time()
    mask = (r < eps) & valid & np.isfinite(best)
    mask = cv.medianBlur(mask.astype(np.uint8), 5).astype(bool)
    n, lab, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv.CC_STAT_AREA] >= min_area
    mask = keep[lab]
    if verbose:
        print(f"feat {t1-t0:.1f}s pm {t2-t1:.1f}s dlf {t3-t2:.1f}s")
    return mask, (oy, ox, best, r, valid)
