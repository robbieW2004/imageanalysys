"""Local JPEG grid origin from the number of DCT zeros.

JPEG quantization sets most high frequency DCT coefficients of every 8 x 8
block to zero, and decoding keeps them (nearly) zero as long as the DCT is
taken on the same grid. On any other of the 64 possible grid origins the
blocks straddle the boundaries and few coefficients are zero. Counting the
zeros therefore finds the grid origin, globally and region by region:
T. Nikoukhah, J. Anger, M. Colom, J.-M. Morel and R. Grompone von Gioi,
"ZERO: a local JPEG grid origin detector based on the number of DCT zeros
and its applications in image forensics", IPOL 11, 2021.

Every pixel belongs to 64 overlapping blocks, one per origin; it votes for
the origin whose block has the most zeros (no vote on a tie, as in flat
areas). The image's grid is the origin with the most votes. A region pasted
from another JPEG at an offset votes for a different origin, and one that
lost its grid (resampled, generated, retouched and saved losslessly before
the final save, or pasted from a PNG) stops voting for the main origin.
Each window is tested against chance (one vote in 64) with a binomial tail
corrected for the number of tests (a contrario: number of false alarms).

This implementation follows the principle of the paper's abstract; the
validation details (window size, tests) are this tool's own.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.stats import binom

ZERO = 0.5  # |coefficient| below this counts as a zero (decoded values are rounded)
CELL = 32  # vote counts are kept per cell of this many pixels
STRIP = 256  # rows per thread when voting
NFA_MAX = 1.0  # windows with fewer expected false alarms than this are detections
MIN_FILL = 0.25  # a different grid needs votes from this share of the window's pixels
MIN_SHARE = 0.3  # and this share of those votes


def luminance(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        return img.astype(np.float32)
    b, g, r = (img[:, :, i].astype(np.float32) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def _zeros(y: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Number of zero AC coefficients of every block on the grid with origin (dy, dx)."""
    h, w = (y.shape[0] - dy) // 8 * 8, (y.shape[1] - dx) // 8 * 8
    if h <= 0 or w <= 0:
        return np.zeros((0, 0), np.int8)
    blocks = y[dy : dy + h, dx : dx + w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8)
    rows = cv.dct(np.ascontiguousarray(blocks), flags=cv.DCT_ROWS).reshape(-1, 8, 8)
    coef = cv.dct(np.ascontiguousarray(rows.transpose(0, 2, 1).reshape(-1, 8)), flags=cv.DCT_ROWS).reshape(-1, 64)
    z = (np.abs(coef[:, 1:]) < ZERO).sum(1, dtype=np.int16)  # AC only: the DC is rarely zero
    return z.reshape(h // 8, w // 8).astype(np.int8)


def votes(image: np.ndarray) -> np.ndarray:
    """Per pixel origin vote 0..63 (dy * 8 + dx), -1 on ties or where no
    block has a zero."""
    y = luminance(image)
    h, w = y.shape
    best = np.full((h, w), -1, np.int8)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        maps = list(pool.map(lambda o: _zeros(y, *divmod(o, 8)), range(64)))

    def strip(r0):
        r1 = min(h, r0 + STRIP)
        top = np.full((r1 - r0, w), -1, np.int8)
        arg = np.full((r1 - r0, w), -1, np.int8)
        tie = np.zeros((r1 - r0, w), bool)
        for o, z in enumerate(maps):
            dy, dx = divmod(o, 8)
            if z.size == 0:
                continue
            # rows r0..r1 of the image fall in block rows (r - dy) // 8 of this origin
            a, b = max(r0, dy), min(r1, dy + z.shape[0] * 8)
            if a >= b:
                continue
            rows = z[(np.arange(a, b) - dy) // 8]
            full = np.repeat(rows, 8, 1)
            c1 = dx + full.shape[1]
            t, g, ti = top[a - r0 : b - r0, dx:c1], arg[a - r0 : b - r0, dx:c1], tie[a - r0 : b - r0, dx:c1]
            greater = full > t
            ti[full == t] = True
            ti[greater] = False
            g[greater] = o
            np.maximum(t, full, out=t)
        arg[tie | (top <= 0)] = -1
        best[r0:r1] = arg

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        list(pool.map(strip, range(0, h, STRIP)))
    return best


@dataclass
class GridMap:
    main: int  # origin with the most votes, -1 when there is no grid
    share: float  # share of the votes it got
    voters: int
    nfa_global: float
    cell: int
    window: int  # cells per window side
    counts: np.ndarray  # (rows, cols, 64) votes per cell and origin
    local_share: np.ndarray  # (rows, cols) main origin share per window, NaN where few votes
    foreign: np.ndarray  # (rows, cols) origin of a significant other grid, -1 where none
    foreign_nfa: np.ndarray  # (rows, cols) its NFA

    @property
    def present(self) -> bool:
        return self.main >= 0 and self.nfa_global < NFA_MAX and self.share > 2 / 64

    @property
    def origin(self) -> tuple[int, int]:
        return divmod(self.main, 8) if self.main >= 0 else (0, 0)

    @property
    def relative(self) -> np.ndarray:
        """Window share of the main grid over the image's (1 = as strong, 0 = gone)."""
        if not self.present:
            return np.full(self.local_share.shape, np.nan)
        return self.local_share / self.share

    def summary(self) -> str:
        if not self.present:
            return (
                "<b>No JPEG grid</b>: no origin collects more DCT zeros than chance. The image was never JPEG "
                "compressed, was resized or rotated after its last JPEG save, or is too flat to tell."
            )
        dy, dx = self.origin
        crop = "on the image's own 8 x 8 grid" if (dy, dx) == (0, 0) else (
            f"at origin ({dy}, {dx}): the image was cropped by {(8 - dy) % 8} row(s) and {(8 - dx) % 8} "
            "column(s) (modulo 8) after its last JPEG compression, or the grid comes from an earlier save"
        )
        rel = self.relative
        good = np.isfinite(rel)
        weak = int(np.sum(rel[good] < 0.3)) if good.any() else 0
        foreign = self.foreign >= 0
        text = (
            f"<b>JPEG grid found</b> {crop}: {self.share * 100:.0f}% of {self.voters:,} pixel votes "
            f"(chance is 1.6%, NFA 10^{np.log10(max(self.nfa_global, 1e-300)):.0f}). "
            f"{weak} of {int(good.sum())} windows keep less than 30% of it"
        )
        if foreign.any():
            origins = sorted({divmod(int(o), 8) for o in self.foreign[foreign]})
            text += (
                f"; <b>{int(foreign.sum())} window(s) carry a different grid</b> "
                f"({', '.join(str(o) for o in origins[:4])}{' ...' if len(origins) > 4 else ''}): content pasted from "
                "another JPEG at an offset"
            )
        return text + "."


def analyse(image: np.ndarray, window: int = 64) -> GridMap:
    """Votes, the main grid, and windows of ``window`` pixels (a multiple of
    the 32 pixel cell) tested for a missing or different grid."""
    v = votes(image)
    h, w = v.shape
    k = max(1, int(round(window / CELL)))
    rows, cols = h // CELL, w // CELL
    counts = np.zeros((rows, cols, 64), np.int32)
    if rows and cols:
        vv = v[: rows * CELL, : cols * CELL]
        cell_index = (np.arange(rows * CELL) // CELL)[:, None] * cols + (np.arange(cols * CELL) // CELL)[None, :]
        ok = vv >= 0
        flat = cell_index[ok].astype(np.int64) * 64 + vv[ok]
        counts = np.bincount(flat, minlength=rows * cols * 64).reshape(rows, cols, 64).astype(np.int32)
    total = counts.sum((0, 1))
    voters = int(total.sum())
    if voters == 0:
        z = np.zeros((0, 0))
        return GridMap(-1, 0.0, 0, 1.0, CELL, k, counts, z, z.astype(int), z)
    main = int(total.argmax())
    share = float(total[main] / voters)
    nfa_global = 64 * float(binom.sf(total[main] - 1, voters, 1 / 64))

    kr, kc = min(k, rows), min(k, cols)
    win = sum(counts[i : rows - kr + 1 + i, j : cols - kc + 1 + j] for i in range(kr) for j in range(kc))
    n = win.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        local_share = np.where(n >= 0.05 * kr * kc * CELL * CELL, win[..., main] / n, np.nan)
    others = win.copy()
    others[..., main] = -1
    alt = others.argmax(2)
    alt_k = np.take_along_axis(win, alt[..., None], 2)[..., 0]
    tests = max(1, win.shape[0] * win.shape[1]) * 63
    nfa = tests * binom.sf(alt_k - 1, np.maximum(n, 1), 1 / 64)
    # a different grid: significant, stronger than the main one in that window,
    # and carried by enough of it (a few votes in a flat window follow the content, not a grid)
    pixels = kr * kc * CELL * CELL
    strong = (n >= MIN_FILL * pixels) & (alt_k >= MIN_SHARE * np.maximum(n, 1))
    foreign = np.where((nfa < NFA_MAX) & (alt_k > win[..., main]) & strong, alt, -1)
    return GridMap(main, share, voters, nfa_global, CELL, kr, counts, local_share, foreign, nfa)


def expand(m: np.ndarray, shape: tuple[int, int], g: GridMap) -> np.ndarray:
    """A window grid at full size (each value over its window's central cell
    block); NaN elsewhere."""
    out = np.full(shape, np.nan, np.float32)
    if m.size == 0:
        return out
    cell = g.cell
    big = cv.resize(m.astype(np.float32), (m.shape[1] * cell, m.shape[0] * cell), interpolation=cv.INTER_NEAREST)
    off = (g.window - 1) * cell // 2
    h, w = min(big.shape[0], shape[0] - off), min(big.shape[1], shape[1] - off)
    out[off : off + h, off : off + w] = big[:h, :w]
    return out


def score_map(image: np.ndarray, window: int = 64) -> np.ndarray:
    """Per pixel: how much of the image's grid a window lacks (0 = all, 1 =
    none or a different grid); 0 everywhere without a grid."""
    g = analyse(image, window)
    shape = np.asarray(image).shape[:2]
    if not g.present:
        return np.zeros(shape, np.float32)
    lack = np.clip(1 - np.nan_to_num(g.relative, nan=1.0), 0, 1)
    lack[g.foreign >= 0] = 1
    return np.nan_to_num(expand(lack, shape, g), nan=0.0)
