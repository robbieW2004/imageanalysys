"""Noise Level Function: noise measured against the image's own noise curve.

Sensor noise grows with brightness (shot noise) on top of a constant floor
(read noise and quantization), so a dark sky and a bright wall of the same
photo carry different noise levels by nature. Comparing raw noise levels
across an image, as block noise maps do, mixes that dependence with real
inconsistencies. Here every 32 x 32 block gets a noise estimate from the
high pass residual of its flat pixels (Immerkaer's operator, with edges
masked out as in Tai and Yang), the image's noise level function is the
lower part of the noise spread at each brightness, and each block is
judged by how far it sits above or below that curve at its own brightness.

Regions that are too clean for their brightness were smoothed, upscaled,
inpainted or generated; regions that are too noisy were pasted from a
noisier source or had noise added. Limits: in camera noise reduction and
sharpening depend on content (out of focus areas and skies are often
cleaner), a final JPEG save below about quality 95 wipes much of the fine
noise, and heavy texture hides noise entirely (such blocks are skipped).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

BLOCK = 32
LAPLACE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
LAPLACE_GAIN = 6 * np.sqrt(2 / np.pi)  # mean |residual| of unit Gaussian noise
MIN_FLAT = 0.25  # share of flat pixels a block needs
MAX_CLIP = 0.02  # share of clipped pixels a block may have
TEXTURE = 2.5  # blocks with this many times the image's median content gradient are skipped
BINS = 12
QUANTILE = 0.4  # the curve follows this quantile of the noise at each brightness
FLAG = 0.7  # |log ratio| of a flagged window (a factor of 2 in noise)
MIN_BLOCKS = 8  # smallest flagged region, in blocks


def luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    return cv.cvtColor(image, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)


def _cut(a: np.ndarray, b: int) -> np.ndarray:
    h, w = a.shape[0] // b, a.shape[1] // b
    return a[: h * b, : w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, b * b)


def _curve(mean: np.ndarray, sigma: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Noise level function: a low quantile of the block noise per brightness bin."""
    if ok.sum() < 16:
        return np.zeros(0), np.zeros(0)
    edges = np.quantile(mean[ok], np.linspace(0, 1, BINS + 1))
    level, noise = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = ok & (mean >= a) & (mean <= b)
        if sel.sum() >= 8:
            level.append(float(np.median(mean[sel])))
            noise.append(float(np.quantile(sigma[sel], QUANTILE)))
    level, noise = np.array(level), np.array(noise)
    keep = np.r_[True, np.diff(level) > 1e-6] if len(level) else np.zeros(0, bool)
    return level[keep], noise[keep]


def curve_at(mean: np.ndarray, level: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """The curve at any brightness, held flat beyond the outer bins. A shot noise taper
    towards black and white flagged more untouched camera photos (tone curves lift the
    noise in the shadows), so the flat hold stays."""
    return np.interp(np.asarray(mean, np.float64), level, noise)


def _windows(values: np.ndarray, ok: np.ndarray, k: int = 3) -> np.ndarray:
    """Median of the valid blocks in each k x k neighbourhood (NaN with fewer than half)."""
    h, w = values.shape
    p = k // 2
    v = np.pad(np.where(ok, values, np.nan), p, constant_values=np.nan)
    stack = np.lib.stride_tricks.sliding_window_view(v, (k, k)).reshape(h, w, k * k)
    count = np.isfinite(stack).sum(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(stack, -1)
    out[count < k * k // 2 + 1] = np.nan
    return out


@dataclass
class NoiseMap:
    block: int
    mean: np.ndarray  # block brightness
    sigma: np.ndarray  # block noise (grey levels)
    ok: np.ndarray  # blocks with a usable estimate
    level: np.ndarray  # curve: brightness
    noise: np.ndarray  # curve: noise at that brightness
    ratio: np.ndarray  # log(block noise / curve), smoothed over 3 x 3 blocks, centred
    flags: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int8))  # -1 too clean, +1 too noisy

    def __post_init__(self):
        if self.flags.shape != self.ratio.shape:
            self.flags = np.zeros(self.ratio.shape, np.int8)

    @property
    def usable(self) -> bool:
        return len(self.level) >= 3

    def expected(self, mean: np.ndarray) -> np.ndarray:
        return curve_at(mean, self.level, self.noise) if self.usable else np.full_like(mean, np.nan)

    def summary(self) -> str:
        if not self.usable:
            return "Too few flat, unclipped blocks to fit a noise level function."
        lines = [
            f"Noise level function from {int(self.ok.sum())} of {self.ok.size} blocks: "
            f"{self.noise.min():.2f} to {self.noise.max():.2f} grey levels over brightness "
            f"{self.level.min():.0f} to {self.level.max():.0f}."
        ]
        if self.noise.max() < 0.45:
            lines.append(
                "The noise sits near the rounding floor (about 0.3): the camera or a later save removed "
                "most of it, so only content noisier than the rest can stand out."
            )
        clean, noisy = (self.flags < 0).sum(), (self.flags > 0).sum()
        if clean or noisy:
            parts = []
            if clean:
                parts.append(f"{clean} block(s) at least twice as clean as their brightness predicts")
            if noisy:
                parts.append(f"{noisy} block(s) at least twice as noisy")
            lines.append(
                "Candidates: " + " and ".join(parts) + ". In camera noise reduction also cleans skies and "
                "out of focus areas, so weigh flags that follow object outlines, not scene depth."
            )
        else:
            lines.append("No region departs from the noise curve by a factor of 2.")
        return " ".join(lines)


def analyse(image: np.ndarray, block: int = BLOCK) -> NoiseMap:
    y = luminance(image)
    residual = np.abs(cv.filter2D(y, -1, LAPLACE, borderType=cv.BORDER_REFLECT))
    smooth = cv.GaussianBlur(y, (0, 0), 2.0)  # content gradients; noise barely survives this blur
    grad = np.hypot(cv.Sobel(smooth, cv.CV_32F, 1, 0), cv.Sobel(smooth, cv.CV_32F, 0, 1))
    shape = (y.shape[0] // block, y.shape[1] // block)
    empty = np.zeros(shape)
    if min(shape) < 3:
        return NoiseMap(block, empty, empty, empty.astype(bool), np.zeros(0), np.zeros(0), empty * np.nan)

    flat_threshold = 1.5 * np.median(grad[::2, ::2])  # a 3 x 3 Laplacian ignores ramps; only edges leak
    r, g, v = _cut(residual, block), _cut(grad, block), _cut(y, block)
    flat = g < flat_threshold
    n = flat.sum(-1)
    sigma = np.where(flat, r, 0).sum(-1) / np.maximum(n, 1) / LAPLACE_GAIN
    mean = v.mean(-1)
    clipped = ((v <= 2) | (v >= 253)).mean(-1)
    base = (n >= MIN_FLAT * block * block) & (clipped < MAX_CLIP) & (sigma > 0)

    if not base.any():
        return NoiseMap(block, mean, sigma, base, np.zeros(0), np.zeros(0), empty * np.nan)
    # heavy texture leaks into the residual even on its flattest pixels: skip it
    texture = np.median(g, -1)
    ok = base & (texture <= TEXTURE * max(np.median(texture[base]), 1e-3))
    level, noise = _curve(mean, sigma, ok)
    if len(level) < 3:
        return NoiseMap(block, mean, sigma, ok, level, noise, empty * np.nan)

    log_ratio = np.log(np.maximum(sigma, 1e-3) / curve_at(mean, level, noise))
    ratio = _windows(log_ratio, ok)
    good = np.isfinite(ratio)
    if good.any():
        ratio -= np.median(ratio[good])
    result = NoiseMap(block, mean, sigma, ok, level, noise, ratio)
    result.flags = _flags(ratio)
    return result


def _flags(ratio: np.ndarray) -> np.ndarray:
    out = np.zeros(ratio.shape, np.int8)
    r = np.nan_to_num(ratio)
    for sign in (-1, 1):
        mask = (sign * r > FLAG).astype(np.uint8)
        n, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, n):
            if stats[i, cv.CC_STAT_AREA] >= MIN_BLOCKS:
                out[labels == i] = sign
    return out


def expand(m: np.ndarray, shape: tuple[int, int], block: int = BLOCK) -> np.ndarray:
    """Block map to full image size (edges beyond the last full block repeat it)."""
    full = np.repeat(np.repeat(m, block, 0), block, 1)
    out = np.full(shape, np.nan, np.float32)
    h, w = min(shape[0], full.shape[0]), min(shape[1], full.shape[1])
    out[:h, :w] = full[:h, :w]
    if h < shape[0]:
        out[h:, :w] = out[h - 1 : h, :w]
    if w < shape[1]:
        out[:, w:] = out[:, w - 1 : w]
    return out


def score_map(image: np.ndarray) -> np.ndarray:
    """Per pixel suspicion in [0, 1]: departure from the noise curve, a factor of e scores 1."""
    m = analyse(image)
    s = np.clip(np.abs(np.nan_to_num(m.ratio)), 0, 1).astype(np.float32)
    return np.nan_to_num(expand(s, image.shape[:2], m.block))
