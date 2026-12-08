"""Double quantization: aligned double JPEG compression, its first quality, and
where it is missing.

When a JPEG compressed with step ``q1`` (for one DCT frequency) is decoded
and compressed again with step ``q2`` on the same 8x8 grid, a coefficient
that was ``m * q1`` becomes ``round(m * q1 / q2)``. Some output values are
reached by several ``m`` and others by none, so the histogram of each
frequency's quantized coefficients is modulated by the periodic count

    n(k) = #{m : round(m * q1 / q2) = k}

(J. Lukas and J. Fridrich, "Estimation of primary quantization matrix in
double compressed JPEG images", DFRWS 2003). This module

* estimates ``q1`` per frequency by fitting ``n(k)`` to the observed
  histogram divided by a smoothed copy of itself;
* maps the steps to a first JPEG quality when they match libjpeg's tables;
* scores every 8x8 block: a value that ``n(k)`` makes rare is evidence the
  block was compressed only once, i.e. pasted in after the first
  compression (the likelihood ratio idea of Z. Lin, J. He, X. Tang and
  C.-K. Tang, "Fast, automatic and fine-grained tampered JPEG image
  detection via DCT coefficient analysis", Pattern Recognition 42(11), 2009).

It needs an aligned grid (no crop between the two compressions) and q1 != q2;
it is strongest when the first quality is lower than the second.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import uniform_filter1d

from gui.sherloq_app.core.jpeg import ZIG_ZAG, get_tables

FREQS = 15  # AC frequencies used, in zigzag order after DC
RANGE = 40  # histogram bins -RANGE..RANGE


def _dct_matrix() -> np.ndarray:
    k = np.arange(8)[:, None]
    n = np.arange(8)[None, :]
    d = np.sqrt(2 / 8) * np.cos(np.pi * (2 * n + 1) * k / 16)
    d[0] /= np.sqrt(2)
    return d.astype(np.float32)


_D = _dct_matrix()


def luma_dct(image: np.ndarray) -> np.ndarray:
    """Blockwise orthonormal DCT of the JPEG luma channel: (rows, cols, 8, 8).

    Computed as D @ B @ D.T for all blocks at once (same result as cv.dct per
    block, a few times faster than a Python loop)."""
    if image.ndim == 3:
        y = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)[..., 0]
    else:
        y = image
    h, w = (y.shape[0] // 8) * 8, (y.shape[1] // 8) * 8
    blocks = (y[:h, :w].astype(np.float32) - 128).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return np.matmul(np.matmul(_D, blocks), _D.T)


def counts(q1: int, q2: int, kmax: int = RANGE) -> np.ndarray:
    """n(k) for k = -kmax..kmax: how many first stage values land on k."""
    n = np.zeros(2 * kmax + 1)
    m_max = int(np.ceil((kmax + 1) * q2 / q1)) + 1
    m = np.arange(-m_max, m_max + 1)
    k = np.round(m * q1 / q2).astype(int)
    keep = np.abs(k) <= kmax
    np.add.at(n, k[keep] + kmax, 1)
    return n


@dataclass
class FrequencyFit:
    index: int  # zigzag index
    q2: int
    q1: int  # q1 == q2 means no double quantization found
    gain: float  # relative improvement of the fit over "single compression"
    n: np.ndarray  # n(k) for the chosen q1, normalized to mean 1 over the used bins
    errors: np.ndarray | None = None  # fit error for q1 = 1..len
    base: float = 0.0  # fit error of single compression (flat ratio)


def _fit(coefs: np.ndarray, q2: int, kmax: int = RANGE, max_q1: int = 128) -> FrequencyFit:
    vals = coefs[np.abs(coefs) <= kmax].astype(int)
    hist = np.bincount(vals + kmax, minlength=2 * kmax + 1).astype(np.float64)
    # Smooth in the log domain (keeps a Laplacian decay unbiased) after taking
    # out the dead zone bin, whose spike would otherwise leak into its
    # neighbours and look like missing values there.
    flat = hist.copy()
    flat[kmax] = 0.5 * (hist[kmax - 1] + hist[kmax + 1])
    smooth = np.exp(uniform_filter1d(np.log(flat + 1), 5, mode="nearest")) + 1e-9
    ratio = hist / smooth
    weight = np.sqrt(smooth)  # bins with more data count more
    centre = np.abs(np.arange(-kmax, kmax + 1)) >= 1  # the zero bin is special (dead zone)
    w, r = weight[centre], ratio[centre]

    def error(model: np.ndarray) -> float:
        # least squares with a free scale: the smoother's level is arbitrary
        a = float(np.sum(w * r * model) / max(np.sum(w * model * model), 1e-12))
        return float(np.sum(w * (r - a * model) ** 2))

    errors = np.empty(max_q1)
    for q1 in range(1, max_q1 + 1):
        errors[q1 - 1] = error(counts(q1, q2, kmax)[centre])
    base = error(np.ones(int(centre.sum())))  # single compression: flat ratio
    best_q1 = int(np.argmin(errors)) + 1
    gain = (base - errors[best_q1 - 1]) / max(base, 1e-9)
    n = counts(best_q1, q2, kmax)
    n = n / max(n[centre].mean(), 1e-9)
    return FrequencyFit(0, q2, best_q1, float(gain), n, errors, base)


JOINT_GAIN = 0.1  # share of the single compression misfit a first quality table must explain


@dataclass
class DQResult:
    fits: list[FrequencyFit]
    detected: bool
    first_quality: int | None  # libjpeg quality whose table best explains all frequencies
    gain: float  # share of the single compression misfit that table explains
    quality_error: float  # mean |per frequency q1 - table step| at that quality
    quality_range: tuple[int, int] | None  # qualities whose tables fit almost as well
    ceiling: float  # gain if every frequency could pick its own step; much above gain: not libjpeg tables
    traced: int  # frequencies whose histogram shows the first quantization
    block_map: np.ndarray  # (rows, cols) probability that a block was compressed only once


def _table_step(q: int, index: int) -> int:
    u, v = ZIG_ZAG[index]
    return int(get_tables(q)[u, v, 0])


def joint_gains(fits: list[FrequencyFit]) -> np.ndarray:
    """For every libjpeg quality 1..100, the share of the single compression
    misfit explained by taking its luma table as the first quantization.

    Fitting one table to all frequencies at once is what makes the estimate
    reliable: a single sparse frequency easily aliases to a multiple of its
    step, a whole table rarely does."""
    total = sum(f.base for f in fits)
    out = np.zeros(100)
    if total <= 0:
        return out
    for q in range(1, 101):
        err = 0.0
        for f in fits:
            step = min(_table_step(q, f.index), len(f.errors))
            err += f.errors[step - 1]
        out[q - 1] = 1 - err / total
    return out


def analyse(image: np.ndarray, luma_table: np.ndarray) -> DQResult:
    """Double quantization analysis of a decoded JPEG with luma table ``luma_table`` (8x8, natural order)."""
    table = np.asarray(luma_table).reshape(8, 8)
    dct = luma_dct(image)
    rows, cols = dct.shape[:2]
    fits, coefs_all = [], []
    for zi in range(1, FREQS + 1):
        u, v = ZIG_ZAG[zi]
        q2 = int(table[u, v])
        if q2 < 2:
            continue
        coefs = np.round(dct[:, :, u, v] / q2).astype(int)
        fit = _fit(coefs.ravel(), q2)
        fit.index = zi
        fits.append(fit)
        coefs_all.append(coefs)
    gains = joint_gains(fits) if fits else np.zeros(100)
    best = float(gains.max())
    first_q = int(np.argmax(gains)) + 1
    detected = best >= JOINT_GAIN and any(_table_step(first_q, f.index) != f.q2 for f in fits)
    llr = np.zeros((rows, cols))
    q_err, q_range, traced = float("inf"), None, 0
    total = sum(f.base for f in fits)
    ceiling = 1 - sum(float(f.errors.min()) for f in fits) / total if total > 0 else 0.0
    if detected:
        near = np.nonzero(gains >= best - 0.005)[0] + 1
        q_range = (int(near.min()), int(near.max()))
        q_err = float(np.mean([abs(_table_step(first_q, f.index) - f.q1) for f in fits]))
        for f, coefs in zip(fits, coefs_all):
            step = _table_step(first_q, f.index)
            if step == f.q2 or step > len(f.errors) or f.errors[step - 1] > 0.95 * f.base:
                continue  # this frequency carries no double quantization trace
            traced += 1
            n = counts(step, f.q2)
            centre = np.abs(np.arange(-RANGE, RANGE + 1)) >= 1
            n = n / max(n[centre].mean(), 1e-9)
            k = np.clip(coefs, -RANGE, RANGE) + RANGE
            # likelihood ratio single/double for the observed value: 1 / n(k), capped
            contrib = -np.log(np.clip(n[k], 0.05, None))
            contrib[(np.abs(coefs) > RANGE) | (coefs == 0)] = 0.0  # the zero bin carries little information
            llr += contrib
    else:
        first_q = None
    prob = 1 / (1 + np.exp(-(llr - np.median(llr))))
    return DQResult(fits, detected, first_q, best, q_err, q_range, ceiling, traced, prob)


def expand(block_map: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    big = np.kron(block_map, np.ones((8, 8)))
    out = np.zeros(shape)
    out[: big.shape[0], : big.shape[1]] = big
    return out
