"""Periodic traces in the noise residual spectrum.

Camera noise has a smooth spectrum. Upsampling layers of image generators
(GANs, the decoders of latent diffusion models), interpolation and block
coding add periodic patterns to the noise, which show up as isolated peaks
in the power spectrum of the noise residual averaged over many tiles (the
"fingerprint" view of R. Corvi, D. Cozzolino, G. Zingarini, G. Poggi,
K. Nagano and L. Verdoliva, "On the detection of synthetic images generated
by diffusion models", ICASSP 2023).

Peaks at multiples of 1/8 cycle per pixel are also what JPEG's 8 x 8 blocks
and a latent diffusion decoder (8x upsampling) leave, so they are reported
apart from the other peaks; on a file with no JPEG history they point to
generation or 2x, 4x, 8x upscaling. The local map measures, tile by tile,
how much of the residual energy sits at the peak frequencies: a generated
fill inside a camera photo lights up there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np
from scipy.ndimage import median_filter

TILE = 256  # spectrum tile: a power of two puts every k/8 on a bin
MAX_TILES = 400
PEAK = 2.0  # natural log units above the local spectral background (7.4x)
DC = 3  # bins around zero frequency that are not peaks


@dataclass
class Peak:
    fx: float  # cycles per pixel, -0.5..0.5
    fy: float
    strength: float  # natural log units above the background

    @property
    def on_grid(self) -> bool:
        """At a multiple of 1/8 cycle per pixel on both axes."""
        return abs(self.fx * 8 - round(self.fx * 8)) < 0.02 and abs(self.fy * 8 - round(self.fy * 8)) < 0.02

    @property
    def period(self) -> str:
        parts = []
        for f in (self.fx, self.fy):
            parts.append("inf" if abs(f) < 1e-9 else f"{1 / abs(f):.2f}")
        return " x ".join(parts)


@dataclass
class Spectrum:
    tile: int
    tiles: int
    log_power: np.ndarray  # (tile, tile) centred, natural log
    whitened: np.ndarray  # log power minus the local background
    peaks: list[Peak] = field(default_factory=list)

    @property
    def off_grid(self) -> list[Peak]:
        return [p for p in self.peaks if not p.on_grid]

    @property
    def grid(self) -> list[Peak]:
        return [p for p in self.peaks if p.on_grid]

    def summary(self, jpeg_history: bool | None = None) -> str:
        if not self.tiles:
            return "The image is smaller than one spectrum tile."
        head = f"Noise residual spectrum averaged over {self.tiles} tile(s) of {self.tile} px. "
        if not self.peaks:
            return head + "<b>No periodic peaks</b>: the residual looks like camera or scanner noise."
        text = head
        if self.off_grid:
            top = sorted(self.off_grid, key=lambda p: -p.strength)[:4]
            text += (
                f"<b>{len(self.off_grid)} peak(s) off the 8 pixel grid</b> (strongest periods "
                + ", ".join(f"{p.period} px ({p.strength:.1f})" for p in top)
                + "): resampling by a factor other than 2, 4 or 8, a generator's upsampling pattern, halftoning "
                "or a periodic texture in the scene. "
            )
        if self.grid:
            text += f"{len(self.grid)} peak(s) on the 8 pixel grid: "
            if jpeg_history:
                text += "expected from the JPEG compression this image went through. "
            elif jpeg_history is False:
                text += (
                    "<b>no JPEG history explains them</b>: 2x, 4x or 8x upscaling or a generator decoder "
                    "(latent diffusion upsamples 8x). "
                )
            else:
                text += "JPEG blocks, 2x, 4x or 8x upscaling, or a generator decoder. "
        return text


def residual(image: np.ndarray) -> np.ndarray:
    """Gray image minus its 3 x 3 median: the noise and fine pattern, without
    most edges."""
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    g = np.asarray(g, np.uint8)
    return g.astype(np.float32) - cv.medianBlur(g, 3).astype(np.float32)


def _window(n: int) -> np.ndarray:
    w = np.hanning(n).astype(np.float32)
    return np.outer(w, w)


def _tiles(shape: tuple[int, int], tile: int, step: int, limit: int | None = None) -> list[tuple[int, int]]:
    ys = range(0, shape[0] - tile + 1, step)
    xs = range(0, shape[1] - tile + 1, step)
    pos = [(y, x) for y in ys for x in xs]
    if limit and len(pos) > limit:
        pos = [pos[i] for i in np.linspace(0, len(pos) - 1, limit).round().astype(int)]
    return pos


def analyse(image: np.ndarray, tile: int = TILE) -> Spectrum:
    r = residual(image)
    pos = _tiles(r.shape, tile, tile, MAX_TILES)
    if not pos:
        z = np.zeros((tile, tile))
        return Spectrum(tile, 0, z, z.copy())
    win = _window(tile)
    power = np.zeros((tile, tile), np.float64)
    for y, x in pos:
        t = r[y : y + tile, x : x + tile]
        f = cv.dft((t - t.mean()) * win, flags=cv.DFT_COMPLEX_OUTPUT)
        power += cv.magnitude(f[..., 0], f[..., 1]).astype(np.float64) ** 2
    power = np.fft.fftshift(power / len(pos))
    log_power = np.log(power + 1e-12)
    background = median_filter(log_power, size=9, mode="wrap")
    whitened = log_power - background
    c = tile // 2
    peaks = []
    # local maxima with wrap around: the Nyquist row and column (index 0) neighbour the last bins
    around = np.max([np.roll(whitened, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    local_max = whitened >= around
    for iy, ix in zip(*np.nonzero((whitened > PEAK) & local_max)):
        fy, fx = (iy - c) / tile, (ix - c) / tile
        if abs(iy - c) <= DC and abs(ix - c) <= DC:
            continue
        # -0.5 and +0.5 cycles per pixel are the same frequency (Nyquist)
        fy, fx = (0.5 if fy == -0.5 else fy), (0.5 if fx == -0.5 else fx)
        # a real signal's spectrum is symmetric: keep one half plane
        if fy < 0 or (fy == 0 and fx < 0):
            continue
        peaks.append(Peak(float(fx), float(fy), float(whitened[iy, ix])))
    peaks.sort(key=lambda p: -p.strength)
    kept: list[Peak] = []
    for p in peaks:  # window leakage around a stronger peak, also across the Nyquist wrap
        near = [
            q
            for q in kept
            for sy, sx in ((1, 1), (-1, -1))
            if _wrapped(sy * p.fy - q.fy) * tile <= 1.5 and _wrapped(sx * p.fx - q.fx) * tile <= 1.5
        ]
        if not near:
            kept.append(p)
    return Spectrum(tile, len(pos), log_power, whitened, kept)


def _wrapped(d: float) -> float:
    return abs((d + 0.5) % 1.0 - 0.5)


def grid_frequencies() -> list[tuple[float, float]]:
    """The multiples of 1/8 cycle per pixel (one half plane, no DC): where 8x8
    block coding and 2x, 4x, 8x upsampling put their energy."""
    out = []
    for ky in range(0, 5):
        for kx in range(-3, 5):
            if ky == 0 and kx <= 0:
                continue
            if ky == 4 and kx < 0:
                continue
            out.append((kx / 8, ky / 8))
    return out


def local_map(image: np.ndarray, spectrum: Spectrum, tile: int = 64, step: int = 32) -> np.ndarray:
    """Per tile share of the residual power at the peak frequencies (or the 8
    pixel grid frequencies when the image has no peak), relative
    to the share the same number of bins would hold on average (1 = no
    excess), on a grid of ``step`` pixels; NaN where flat."""
    r = residual(image)
    rows, cols = max(0, (r.shape[0] - tile) // step + 1), max(0, (r.shape[1] - tile) // step + 1)
    out = np.full((rows, cols), np.nan)
    if rows == 0 or cols == 0:
        return out
    # the image's own peaks, else the 8 pixel grid frequencies: a generated
    # fill too small to raise a peak in the whole image still stands out locally
    freqs = [(p.fx, p.fy) for p in spectrum.peaks] or grid_frequencies()
    bins = set()
    for fx, fy in freqs:
        for sy, sx in ((1, 1), (-1, -1)):
            bins.add((int(round(sy * fy * tile)) % tile, int(round(sx * fx * tile)) % tile))
    idx = tuple(np.array(sorted(bins)).T)
    win = _window(tile)
    for i in range(rows):
        for j in range(cols):
            t = r[i * step : i * step + tile, j * step : j * step + tile]
            if t.std() < 0.5:
                continue
            f = cv.dft((t - t.mean()) * win, flags=cv.DFT_COMPLEX_OUTPUT)
            p = f[..., 0] ** 2 + f[..., 1] ** 2
            total = float(p.sum())
            if total <= 0:
                continue
            out[i, j] = float(p[idx].sum()) / total * (p.size / len(idx[0]))
    return out


def score_map(image: np.ndarray, tile: int = 64, step: int = 32) -> np.ndarray:
    """Per pixel excess of power at the image's peak frequencies (or the 8
    pixel grid ones when it has none); 0 where flat."""
    s = analyse(image)
    out = expand(local_map(image, s, tile, step), image.shape[:2], tile, step)
    return np.where(np.isfinite(out), out, 0).astype(np.float32)


def expand(m: np.ndarray, shape: tuple[int, int], tile: int = 64, step: int = 32) -> np.ndarray:
    """A :func:`local_map` grid at full image size (each tile's value over its
    central step x step cell); NaN stays NaN."""
    out = np.full(shape, np.nan, np.float32)
    if m.size == 0:
        return out
    big = cv.resize(m.astype(np.float32), (m.shape[1] * step, m.shape[0] * step), interpolation=cv.INTER_NEAREST)
    off = (tile - step) // 2
    h, w = min(big.shape[0], shape[0] - off), min(big.shape[1], shape[1] - off)
    out[off : off + h, off : off + w] = big[:h, :w]
    return out


def render_spectrum(values: np.ndarray, size: int = 512, top: float | None = None) -> np.ndarray:
    """A centred spectrum as a BGR picture of ``size`` pixels."""
    v = np.asarray(values, np.float32)
    lo = float(np.percentile(v, 1))
    hi = float(top if top is not None else np.percentile(v, 99.9))
    norm = np.clip((v - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv.resize(cv.applyColorMap(norm, cv.COLORMAP_INFERNO), (size, size), interpolation=cv.INTER_NEAREST)
