"""JPEG compatibility of losslessly saved images.

A JPEG decoder turns every 8 x 8 block of quantized DCT coefficients back
into pixels. Taking the DCT of a decoded block on the same grid gives the
quantized values again, each a multiple of its quantization step, up to the
small error of rounding the pixels to integers. An image that went through
JPEG and was then saved losslessly (PNG, TIFF, BMP, a screenshot of a
decoded file) keeps this lattice in every untouched block; any later edit
(retouching, pasting, text, resampling) moves the coefficients off it.

1. The grid origin comes from the JPEG Grid Map (DCT zero votes).
2. The quantization step of each of the 64 frequencies is estimated from the
   coefficients' periodicity: the largest step q whose lattice explains
   nearly all coefficients beyond the noise (the principle of
   Z. Fan and R. de Queiroz, "Identification of bitmap compression history:
   JPEG detection and quantizer estimation", IEEE TIP 12(2), 2003). A
   frequency whose coefficients are all near zero has an unknown, large
   step; it then only admits zero.
3. Every block is tested against the lattice: the number of informative
   frequencies whose coefficient lies farther from it than the rounding
   noise allows, compared with the rate seen in the whole image (binomial
   tail, as in the compatibility test of J. Fridrich, M. Goljan and R. Du,
   "Steganalysis based on JPEG compatibility", SPIE Multimedia Systems and
   Applications IV, 2001).

Thresholds and the block test are this tool's own. Limits: only for files
that are not JPEG themselves (a final JPEG save puts every block on its own
lattice again); colour images carry a little extra noise from the colour
conversion; blocks with clipped pixels (0 or 255) are not tested; global
changes after the JPEG (resizing, filtering, colour grading) remove the
lattice everywhere, and then the tool says no JPEG history was found.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.stats import binom

from gui.sherloq_app.core import jpeg as J
from gui.sherloq_app.core import jpeg_grid as JG

MAX_Q = 255  # largest step tested (baseline JPEG tables are 8 bit)
LOCK = 0.6  # share of coefficients a step's lattice must explain (edited areas add off lattice values)
MIN_NONZERO = 20  # coefficients beyond the noise needed to estimate a step
NOISE_FLOOR = 0.25
MIN_INFORMATIVE = 4  # a block needs this many informative frequencies to be tested
P_LIMIT = 1e-6  # binomial tail below which a block is incompatible
LONE = 12.0  # -log10 p an isolated incompatible block needs


def _blocks(y: np.ndarray, dy: int, dx: int):
    h, w = (y.shape[0] - dy) // 8 * 8, (y.shape[1] - dx) // 8 * 8
    if h <= 0 or w <= 0:
        return np.zeros((0, 0, 64), np.float32), (0, 0)
    b = y[dy : dy + h, dx : dx + w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    return b, (h // 8, w // 8)


def dct_blocks(y: np.ndarray, dy: int, dx: int):
    """Orthonormal 2D DCT (the JPEG transform) of every block on the grid
    (dy, dx), (rows, cols, 64), for the level shifted luminance."""
    b, shape = _blocks(y - 128.0, dy, dx)
    if not len(b):
        return np.zeros((*shape, 64), np.float32), shape
    rows = cv.dct(np.ascontiguousarray(b.reshape(-1, 8)), flags=cv.DCT_ROWS).reshape(-1, 8, 8)
    coef = cv.dct(np.ascontiguousarray(rows.transpose(0, 2, 1).reshape(-1, 8)), flags=cv.DCT_ROWS)
    coef = coef.reshape(-1, 8, 8).transpose(0, 2, 1).reshape(*shape, 64)
    return coef, shape


def clipped_blocks(image: np.ndarray, dy: int, dx: int, shape) -> np.ndarray:
    img = np.asarray(image)
    sat = (img == 0) | (img == 255)
    if sat.ndim == 3:
        sat = sat.any(2)
    h, w = shape[0] * 8, shape[1] * 8
    s = sat[dy : dy + h, dx : dx + w].reshape(shape[0], 8, shape[1], 8)
    return s.any((1, 3))


def estimate_step(c: np.ndarray, noise: float) -> tuple[int, float]:
    """Quantization step of one frequency from its coefficients (unclipped
    blocks), 0 when unknown (too few coefficients beyond the noise), and the
    share of coefficients the chosen lattice explains. The largest step
    whose lattice explains at least LOCK of the coefficients wins: its
    divisors explain them too, its multiples and larger steps do not."""
    tol = _tolerance(noise)
    big = c[np.abs(c) > 2 * tol]  # well beyond the rounding noise
    if big.size < MIN_NONZERO:
        return 0, 1.0
    top = int(min(MAX_Q, np.abs(big).max() + tol))  # larger steps round everything to zero
    cands = []
    for q in range(2, top + 1):
        d = np.abs(big - q * np.round(big / q))
        fit = float(np.mean(d <= tol))
        if fit >= LOCK:
            cands.append((q, fit, float(np.median(d))))
    if not cands:
        return 1, 1.0
    # the true step and its divisors sit on the lattice up to the rounding
    # noise; a neighbouring step (q + 1) passes the loose tolerance but is
    # off by a whole unit: keep the largest step with the smallest residual
    floor = min(r for _, _, r in cands)
    best, share = max((q, f) for q, f, r in cands if r <= floor + max(0.5 * noise, 0.15))
    return best, share


def _tolerance(noise: float) -> float:
    return max(1.0, 3.5 * noise)


@dataclass
class Compat:
    jpeg_history: bool
    origin: tuple[int, int]
    table: np.ndarray  # (8, 8) estimated steps, 0 = unknown
    quality: int | None  # closest libjpeg quality of the known steps
    quality_error: float
    noise: float  # lattice noise, DCT units
    rate: float  # share of informative tests off the lattice in the whole image
    tested: np.ndarray  # (rows, cols) bool
    clipped: np.ndarray  # (rows, cols) bool
    off: np.ndarray  # (rows, cols) informative frequencies off the lattice
    informative: np.ndarray  # (rows, cols) informative frequencies
    log_p: np.ndarray  # (rows, cols) -log10 binomial tail, 0 where untested
    incompatible: np.ndarray  # (rows, cols) bool

    def summary(self) -> str:
        if not self.jpeg_history:
            return (
                "<b>No JPEG history found</b>: the coefficients follow no quantization lattice. The image was never "
                "a JPEG, was resized or filtered after it, or is a JPEG file itself (whose last save always fits)."
            )
        known = int((self.table > 0).sum())
        q = f"about quality {self.quality} (libjpeg scale, mean table error {self.quality_error:.1f})" if self.quality else "an unknown quality"
        n = int(self.tested.sum())
        bad = int(self.incompatible.sum())
        dy, dx = self.origin
        crop = f", grid offset ({dx}, {dy}): cropped after the JPEG" if (dy or dx) else ""
        lines = [
            f"<b>Earlier JPEG compression found</b> at {q}; {known} of 64 luminance steps estimated{crop}.",
            f"{n} blocks tested ({int(self.clipped.sum())} with clipped pixels skipped); "
            f"<b>{bad} incompatible</b> ({bad / max(n, 1) * 100:.1f}%): no JPEG decoder with these tables gives "
            "these pixels, so they changed after the JPEG.",
        ]
        return "<br>".join(lines)


def _quality(table: np.ndarray) -> tuple[int | None, float]:
    known = table >= 4  # smaller steps are below the rounding noise and only bound the true step
    if known.sum() < 3:
        return None, float("nan")
    best, err = None, np.inf
    for qual in range(1, 101):
        t = J.get_tables(qual)[:, :, 0]
        e = float(np.abs(t[known] - table[known]).mean())
        if e < err:
            best, err = qual, e
    return best, err


def analyse(image: np.ndarray) -> Compat:
    img = np.asarray(image)
    y = JG.luminance(img).astype(np.float32)
    grid = JG.analyse(img)
    dy, dx = grid.origin if grid.present else (0, 0)
    coef, shape = dct_blocks(y, dy, dx)
    empty = np.zeros(shape, bool)
    zeros = np.zeros(shape)
    if coef.size == 0:
        return Compat(False, (dy, dx), np.zeros((8, 8), int), None, float("nan"), 0, 0, empty, empty, zeros, zeros, zeros, empty)
    clipped = clipped_blocks(img, dy, dx, shape)
    good = coef[~clipped] if (~clipped).any() else coef.reshape(-1, 64)
    # rounding noise in the DCT domain: integer pixels give 1/sqrt(12); the
    # colour conversion adds a little; measure it on near zero high frequencies
    hf = good[:, [63, 62, 55, 54, 47]].ravel()
    small = hf[np.abs(hf) < 2]
    noise = float(max(NOISE_FLOOR, 1.4826 * np.median(np.abs(small)) if small.size else NOISE_FLOOR))
    table = np.zeros(64, int)
    locks = np.ones(64)
    for k in range(1, 64):
        table[k], locks[k] = estimate_step(good[:, k], noise)
    table[0] = 0  # the DC's step is rarely identifiable (smooth DC distribution); not tested
    t8 = table.reshape(8, 8)
    informative_steps = (table >= 4).sum()
    history = bool(grid.present and informative_steps >= 6)
    quality, qerr = _quality(t8)
    # lattice test: steps >= 4 are informative; an unknown step admits only zero
    tol = _tolerance(noise)
    off = np.zeros(shape)
    informative = np.zeros(shape)
    for k in range(1, 64):
        c = coef[..., k]
        if table[k] >= 4:
            d = np.abs(c - table[k] * np.round(c / table[k]))
            informative += 1
            off += d > tol
        elif table[k] == 0:
            nz = np.abs(c) > tol
            informative += 1
            off += nz
    tested = (~clipped) & (informative >= MIN_INFORMATIVE)
    # background rate from the blocks that are not clearly off (edits must not inflate it)
    per = off[tested] / np.maximum(informative[tested], 1)
    calm = per <= np.quantile(per, 0.9) if per.size else per.astype(bool)
    rate = float(off[tested][calm].sum() / max(informative[tested][calm].sum(), 1))
    p0 = min(max(rate, 1e-3), 0.2)
    with np.errstate(divide="ignore"):
        log_p = np.where(tested, -np.log10(np.maximum(binom.sf(off - 1, informative.astype(int), p0), 1e-300)), 0.0)
    if history:
        strong = tested & (log_p > -np.log10(P_LIMIT))
        # edits cover groups of blocks; a lone block needs overwhelming evidence
        neighbours = cv.filter2D(strong.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv.BORDER_CONSTANT) - strong
        incompatible = strong & ((neighbours > 0) | (log_p > LONE))
    else:
        incompatible = empty
    return Compat(history, (dy, dx), t8, quality, qerr, noise, rate, tested, clipped, off, informative, log_p, incompatible)


def expand(blocks: np.ndarray, image_shape, origin) -> np.ndarray:
    """Block values painted on the image grid (zeros outside the tested area)."""
    out = np.zeros(image_shape[:2], np.float32)
    dy, dx = origin
    big = np.kron(blocks.astype(np.float32), np.ones((8, 8), np.float32))
    out[dy : dy + big.shape[0], dx : dx + big.shape[1]] = big
    return out


def score_map(image: np.ndarray) -> np.ndarray:
    c = analyse(image)
    return expand(c.incompatible, np.asarray(image).shape, c.origin)
