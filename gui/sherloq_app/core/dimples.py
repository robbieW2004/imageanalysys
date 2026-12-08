"""JPEG dimples: the corner artifact of directed rounding in camera encoders.

Many camera JPEG encoders compute the DCT with a floor or ceiling instead of
rounding to nearest. Every coefficient then carries the same small bias, and
the inverse transform of a constant bias over all 64 coefficients is almost
an impulse at the block's upper left pixel: one pixel per 8 x 8 block comes
out slightly darker (floor) or brighter (ceiling) than its neighbours. S.
Agarwal and H. Farid, "Photo forensics from JPEG dimples", IEEE WIFS 2017,
found the artifact in a large share of camera models and showed that its
local absence exposes content aware fill, resampling and compositing.

The dimple is far below what the eye sees, so it is measured statistically:
the high pass residual of every 8 x 8 block, minus the block's own mean, is
averaged per pixel position, and a t statistic per position says how far
that average stands from zero. A camera image with dimples has one position
far above the other 63; which one it is gives the JPEG grid, so it also
tells how many rows and columns were cropped off. Locally, windows where the
dimple is missing (pasted, generated, resampled or retouched content) or sits
on another grid (pasted from another JPEG) stand out.

libjpeg (OpenCV, Pillow, most editors) rounds to nearest and leaves no
dimple, so an image saved by an editor carries only the dimples of the
camera that first encoded it; they survive high quality recompression on the
same grid.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np

CLIP = 4.0  # residual clip in 8 bit levels: edges must not swamp a sub level signal
MIN_T = 8.0  # global t for a dimple
MIN_RATIO = 2.0  # the dimple's t over the strongest position outside its 3 x 3 neighbourhood
LOCAL_T = 5.0  # local t for a window's own dimple on another grid
STEP = 64  # local map step in pixels (window = 2 x step)
FLAT = 0.25  # windows whose residual is this flat (levels, std) are not tested


@dataclass
class DimpleMap:
    t: np.ndarray  # (8, 8) t statistic per pixel position in the image's 8 x 8 grid
    amplitude: float  # mean residual excess at the dimple position, 8 bit levels
    blocks: int
    step: int
    local: np.ndarray  # (rows, cols) local t at the global position, signed so that a dimple is positive; NaN where flat
    expected: np.ndarray  # (rows, cols) local t a window would show with the image's dimple amplitude
    local_phase: np.ndarray  # (rows, cols) strongest local position 0..63, -1 where none
    local_best: np.ndarray  # (rows, cols) |t| at that position

    @property
    def best(self) -> tuple[int, int]:
        i = int(np.argmax(np.abs(self.t)))
        return divmod(i, 8)

    @property
    def ratio(self) -> float:
        """|t| at the dimple over the strongest position outside its 3 x 3
        neighbourhood (the inverse DCT spreads part of the dimple onto its
        neighbours, so they do not count as competitors)."""
        i, j = self.best
        a = np.abs(self.t).copy()
        a[np.ix_([(i - 1) % 8, i, (i + 1) % 8], [(j - 1) % 8, j, (j + 1) % 8])] = 0
        return float(abs(self.t[i, j]) / max(a.max(), 1e-9))

    @property
    def present(self) -> bool:
        return bool(abs(self.t[self.best]) >= MIN_T and self.ratio >= MIN_RATIO)

    @property
    def sign(self) -> int:
        return 1 if self.t[self.best] > 0 else -1

    @property
    def relative(self) -> np.ndarray:
        """Local dimple strength over the expected one (1 = as strong as in the
        whole image, 0 = missing); NaN where flat or no dimple."""
        if not self.present:
            return np.full(self.local.shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.local / self.expected

    @property
    def moved(self) -> np.ndarray:
        """Windows whose own dimple sits at another grid position."""
        g = self.best[0] * 8 + self.best[1]
        own = np.abs(np.nan_to_num(self.local))
        return (
            (self.local_phase >= 0)
            & (self.local_phase != g)
            & (self.local_best >= LOCAL_T)
            & (self.local_best >= MIN_RATIO * own)
        )

    def summary(self) -> str:
        i, j = self.best
        t = float(self.t[i, j])
        if not self.present:
            return (
                f"<b>No JPEG dimple</b> (strongest position ({i}, {j}), t = {t:.1f}, "
                f"{self.ratio:.2f} x the strongest position outside its neighbours; a dimple needs |t| &ge; {MIN_T:g} and {MIN_RATIO:g} x). "
                "The encoder rounded to nearest (libjpeg, most editors, many phones), the image was resized, "
                "or it never was a camera JPEG. Absence proves nothing."
            )
        kind = "darker (floor)" if t < 0 else "brighter (ceiling)"
        crop = ((8 - i) % 8, (8 - j) % 8)
        grid = (
            "on the image's own 8 x 8 grid (no crop, or a crop by multiples of 8)"
            if crop == (0, 0)
            else f"at position ({i}, {j}): the camera's grid starts there, so {crop[0]} row(s) and "
            f"{crop[1]} column(s) (modulo 8) were cropped off the top and left"
        )
        rel = self.relative
        good = np.isfinite(rel)
        missing = int(np.sum(rel[good] < 0.35)) if good.any() else 0
        moved = int(self.moved.sum())
        return (
            f"<b>JPEG dimple found</b>: one pixel per block is {kind} by {abs(self.amplitude):.2f} levels, "
            f"t = {t:.1f} over {self.blocks} blocks, {self.ratio:.1f} x the strongest position outside its neighbours. It lies {grid}. "
            f"{missing} of {int(good.sum())} tested windows show less than 35% of the expected dimple"
            + (f"; {moved} window(s) carry a dimple on another grid" if moved else "")
            + "."
        )


def _residual(gray: np.ndarray) -> np.ndarray:
    """Pixel minus the mean of its 8 neighbours, clipped."""
    r = (gray - cv.blur(gray, (3, 3), borderType=cv.BORDER_REFLECT)) * (9 / 8)
    return np.clip(r, -CLIP, CLIP, out=r)


def _cell_sums(image: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per cell of ``step`` pixels: sums of the block centred residual and of
    its square for every one of the 64 positions, and the residual std."""
    img = np.asarray(image)
    h, w = img.shape[:2]
    rows, cols = h // step, w // step
    nb = step // 8
    s1 = np.zeros((rows, cols, 64))
    s2 = np.zeros((rows, cols, 64))
    sd = np.zeros((rows, cols))
    xe = min(w, cols * step + 1)  # one column past the cells for the 3 x 3 neighbourhood

    def row(i):
        y0 = i * step
        a, b = max(0, y0 - 1), min(h, y0 + step + 1)
        part = img[a:b, :xe]
        gray = part.astype(np.float32) if part.ndim == 2 else cv.transform(part, np.full((1, part.shape[2]), 1 / part.shape[2], np.float32))
        r = _residual(gray.astype(np.float32, copy=False))[y0 - a : y0 - a + step, : cols * step]
        blocks = r.reshape(nb, 8, cols * nb, 8).transpose(0, 2, 1, 3).reshape(nb, cols, nb, 64)
        x = blocks - blocks.mean(3, keepdims=True)
        s1[i] = x.sum((0, 2), dtype=np.float64)
        s2[i] = np.square(x).sum((0, 2), dtype=np.float64)
        sd[i] = r.reshape(step, cols, step).std((0, 2))

    if rows and cols:
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
            list(pool.map(row, range(rows)))
    return s1, s2, sd


def _t(s1: np.ndarray, s2: np.ndarray, n: float) -> np.ndarray:
    mean = s1 / n
    var = np.maximum(s2 / n - mean**2, 1e-12)
    return mean / np.sqrt(var / n)


def analyse(image: np.ndarray, step: int = STEP) -> DimpleMap:
    """Global dimple statistics and local maps on windows of 2 x ``step``
    pixels moved by ``step`` (``step`` a multiple of 8)."""
    step = max(8, int(step) // 8 * 8)
    s1, s2, sd = _cell_sums(image, step)
    per_cell = (step // 8) ** 2
    if s1.size == 0:
        z = np.zeros((0, 0))
        return DimpleMap(np.zeros((8, 8)), 0.0, 0, step, z, z, z.astype(int), z)
    n = per_cell * s1.shape[0] * s1.shape[1]
    t = _t(s1.sum((0, 1)), s2.sum((0, 1)), n)
    amplitude = float((s1.sum((0, 1)) / n)[int(np.argmax(np.abs(t)))])
    # windows of 2 x 2 cells (a single cell when the image has only one row or column of them)
    k0, k1 = min(2, s1.shape[0]), min(2, s1.shape[1])

    def win(a):
        return sum(a[i : a.shape[0] - k0 + 1 + i, j : a.shape[1] - k1 + 1 + j] for i in range(k0) for j in range(k1))

    w1, w2 = win(s1), win(s2)
    nw = per_cell * k0 * k1
    tl = _t(w1, w2, nw)
    flat = win(sd[..., None])[..., 0] / (k0 * k1) < FLAT
    g = int(np.argmax(np.abs(t)))
    sign = 1.0 if t.ravel()[g] > 0 else -1.0
    local = sign * tl[..., g]
    local[flat] = np.nan
    # the t this window would show with the image's dimple amplitude and its own noise
    var = np.maximum(w2[..., g] / nw - (w1[..., g] / nw) ** 2, 1e-12)
    expected = abs(amplitude) / np.sqrt(var / nw)
    best = np.abs(tl).argmax(2)
    best_t = np.take_along_axis(np.abs(tl), best[..., None], 2)[..., 0]
    best[flat] = -1
    best_t[flat] = 0
    return DimpleMap(t.reshape(8, 8), amplitude, int(n), step, local, expected, best, best_t)


def expand(m: np.ndarray, shape: tuple[int, int], step: int = STEP) -> np.ndarray:
    """A window grid at full image size: each window's value over its central
    ``step`` x ``step`` cell (windows are 2 x step wide); NaN elsewhere."""
    out = np.full(shape, np.nan, np.float32)
    if m.size == 0:
        return out
    big = cv.resize(m.astype(np.float32), (m.shape[1] * step, m.shape[0] * step), interpolation=cv.INTER_NEAREST)
    off = step // 2
    h, w = min(big.shape[0], shape[0] - off), min(big.shape[1], shape[1] - off)
    out[off : off + h, off : off + w] = big[:h, :w]
    return out


def score_map(image: np.ndarray, step: int = STEP) -> np.ndarray:
    """Per pixel: how much of the image's dimple a window lacks (0 = all there,
    1 = none; windows on another grid count as 1); 0 everywhere when the image
    has no dimple."""
    d = analyse(image, step)
    if not d.present:
        return np.zeros(np.asarray(image).shape[:2], np.float32)
    lack = np.clip(1 - np.nan_to_num(d.relative, nan=1.0), 0, 1)
    lack[d.moved] = 1
    return np.nan_to_num(expand(lack, np.asarray(image).shape[:2], step), nan=0.0)
