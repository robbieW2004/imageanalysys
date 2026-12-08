"""Local illuminant colour estimates.

A region pasted from a photo taken under different light, or recoloured to
match, carries a light colour that disagrees with the rest of the scene
(M. Riess and E. Angelopoulou, "Scene illumination as an indicator of image
manipulation", Information Hiding 2010). This module estimates the light
colour of every cell with the generalized gray edge hypothesis

    e_c = (mean |grad f_c|^p)^(1/p),   f smoothed by a Gaussian of width sigma

(J. van de Weijer, T. Gevers and A. Gijsenij, "Edge-based color constancy",
IEEE Trans. Image Processing 16(9), 2007) and measures the angle between each
estimate and the estimate for the whole image.

Per cell estimates are also pulled by surface colours, so a large angle on a
uniformly coloured object is expected; what counts is a coherent region whose
angle differs from its surroundings with similar content.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np

SATURATED = 250  # pixels at or above this in any channel are clipped
DARK = 12  # pixels whose brightest channel is below this carry only noise
STRIP = 256  # rows per parallel strip


@dataclass
class IlluminantMap:
    cell: int
    global_rgb: np.ndarray  # (3,) unit vector, RGB order
    local_rgb: np.ndarray  # (rows, cols, 3) unit vectors, nan where unreliable
    angle: np.ndarray  # (rows, cols) degrees from the global estimate, nan where unreliable
    weight: np.ndarray  # (rows, cols) share of usable pixels times edge energy

    def summary(self) -> str:
        good = np.isfinite(self.angle)
        if not good.any():
            return "No cell had enough unsaturated texture to estimate its light colour."
        a = self.angle[good]
        r, g, b = self.global_rgb / self.global_rgb.max()
        return (
            f"Global light colour (R:G:B) {r:.2f} : {g:.2f} : {b:.2f}. "
            f"{good.sum()} of {good.size} cells usable; angle to it: median {np.median(a):.1f} deg, "
            f"95th percentile {np.percentile(a, 95):.1f} deg."
        )


def _gradients(image: np.ndarray, sigma: float) -> np.ndarray:
    f = image.astype(np.float32)
    if sigma > 0:
        f = cv.GaussianBlur(f, (0, 0), sigma)
    gx = cv.Sobel(f, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(f, cv.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)  # (h, w, 3) BGR


def _channel_max(image: np.ndarray) -> np.ndarray:
    b, g, r = cv.split(image)
    return cv.max(cv.max(b, g), r)


def _blocks(a: np.ndarray, cell: int) -> np.ndarray:
    """View of the whole ``cell`` x ``cell`` blocks of a 2D or 3D array as
    (rows, cols, cell * cell[, channels])."""
    rows, cols = a.shape[0] // cell, a.shape[1] // cell
    b = a[: rows * cell, : cols * cell].reshape(rows, cell, cols, cell, *a.shape[2:])
    return b.swapaxes(1, 2).reshape(rows, cols, cell * cell, *a.shape[2:])


def usable(image: np.ndarray) -> np.ndarray:
    """Pixels neither clipped (nor next to a clipped one) nor too dark."""
    top = _channel_max(image)
    clipped = cv.dilate((top >= SATURATED).astype(np.uint8), np.ones((5, 5), np.uint8))
    return (clipped == 0) & (top >= DARK)


def _estimate(grad: np.ndarray, ok: np.ndarray, p: float) -> np.ndarray | None:
    g = grad[ok]
    if len(g) == 0:
        return None
    e = np.power(np.mean(np.power(g.astype(np.float64), p), axis=0), 1 / p)[::-1]  # RGB
    n = np.linalg.norm(e)
    return e / n if n > 0 else None


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.clip(np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12), -1, 1)
    return np.degrees(np.arccos(cos))


def greyness(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Grey index of every pixel (lower = more likely a grey surface).

    In log space a light colour is an additive constant per channel, so the
    local contrast of a grey surface is the same in all three channels whatever
    the light. The index is the spread of the three log contrasts relative to
    their mean (Yang, Gao and Li, "Efficient illuminant estimation for color
    constancy using grey pixels", CVPR 2015); it is unchanged by a colour cast."""
    h = image.shape[0]
    chans = image.shape[2] if image.ndim == 3 else 1
    # log(v + 1) of 8 bit input is a 256 entry table (the same values cv.log gives)
    log_lut = cv.log(np.arange(256, dtype=np.float32).reshape(1, 256) + 1.0) if image.dtype == np.uint8 else None
    # the Laplacian and the blur reach 1 + 4 * sigma rows: strips overlap by
    # more than that and keep only their own rows, so the result is the same
    # as filtering the whole image at once
    margin = 2 + int(np.ceil(4 * sigma))
    gi = np.empty(image.shape[:2], np.float32)
    third = np.full((1, chans), 1 / chans, np.float32)

    def strip(y0: int) -> None:
        # whole pipeline per row strip on all cores (OpenCV and NumPy release
        # the GIL): a 48 MP photo otherwise takes seconds and 2 GB
        a, b = max(y0 - margin, 0), min(y0 + STRIP + margin, h)
        part = image[a:b]
        f = cv.LUT(part, log_lut) if log_lut is not None else cv.log(part.astype(np.float32) + 1.0)
        c = cv.GaussianBlur(cv.Laplacian(f, cv.CV_32F, ksize=3), (0, 0), sigma)
        s = np.abs(c[y0 - a : y0 - a + min(STRIP, h - y0)]).reshape(-1, image.shape[1], chans)
        mean = cv.transform(s, third).reshape(s.shape[:2])
        d = s - mean[..., None]
        var = cv.transform(d * d, third).reshape(s.shape[:2])
        g = np.sqrt(var) / (mean + 1e-6)
        g[mean < 0.02] = np.inf  # no local contrast: no information
        gi[y0 : y0 + STRIP] = g

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        list(pool.map(strip, range(0, h, STRIP)))
    return gi


def illuminant_map(
    image: np.ndarray,
    cell: int = 24,
    p: float = 6.0,
    sigma: float = 1.0,
    min_usable: float = 0.5,
    method: str = "grey",
    grey_share: float = 0.1,
) -> IlluminantMap:
    """Illuminant per ``cell`` x ``cell`` block and for the whole image.

    ``method`` "grey" averages the colour of the greyest ``grey_share`` of each
    cell's pixels (robust to surface colour); "edge" uses the gray edge
    estimate of all usable pixels."""
    if method == "grey":
        return _grey_map(image, cell, min_usable, grey_share)
    return _edge_map(image, cell, p, sigma, min_usable)


def _grey_map(image: np.ndarray, cell: int, min_usable: float, grey_share: float) -> IlluminantMap:
    if image.ndim != 3:
        raise ValueError("the illuminant map needs a colour image")
    ok = usable(image)
    gi = greyness(image)
    gi[~ok] = np.inf
    finite = np.isfinite(gi)
    if finite.sum() > 100:
        thr = np.percentile(gi[finite], 100 * grey_share)
        sel = finite & (gi <= thr)
        g = image[sel].mean(axis=0, dtype=np.float64)[::-1]  # RGB
    else:
        g = np.ones(3)
    g = g / np.linalg.norm(g)
    rows, cols = image.shape[0] // cell, image.shape[1] // cell
    local = np.full((rows, cols, 3), np.nan)
    weight = np.zeros((rows, cols))
    need = max(8, int(grey_share * cell * cell * 0.5))
    if rows and cols:
        gb = _blocks(gi, cell)  # (rows, cols, n)
        fin = np.isfinite(gb).sum(axis=2)
        good = (_blocks(ok, cell).mean(axis=2) >= min_usable) & (fin >= need)
        kk = np.maximum(need, (grey_share * fin).astype(int))  # pixels averaged per cell
        top = min(int(kk[good].max()) if good.any() else need, cell * cell)
        # the ``top`` greyest pixels of every cell, in order
        idx = np.argpartition(gb, top - 1, axis=2)[..., :top]
        vals = np.take_along_axis(gb, idx, axis=2)
        order = np.argsort(vals, axis=2)
        idx = np.take_along_axis(idx, order, axis=2)
        vals = np.take_along_axis(vals, order, axis=2)
        take = np.arange(top)[None, None, :] < kk[..., None]
        colours = np.take_along_axis(_blocks(image, cell), idx[..., None], axis=2)[..., ::-1].astype(np.float64)
        n = np.maximum(kk, 1)[..., None]
        est = (colours * take[..., None]).sum(axis=2) / n
        mean_gi = np.where(take, vals, 0).sum(axis=2) / n[..., 0]
        norm = np.linalg.norm(est, axis=2)
        good &= norm > 0
        local[good] = est[good] / norm[good][:, None]
        weight[good] = 1.0 / (1e-3 + mean_gi[good])  # greyer cells are more trustworthy
    angle = angle_between(local, g[None, None, :])
    angle[~np.isfinite(local).all(axis=2)] = np.nan
    return IlluminantMap(cell, g, local, angle, weight)


def _edge_map(image: np.ndarray, cell: int, p: float, sigma: float, min_usable: float) -> IlluminantMap:
    if image.ndim != 3:
        raise ValueError("the illuminant map needs a colour image")
    grad = _gradients(image, sigma)
    ok = usable(image)
    g = _estimate(grad, ok, p)
    if g is None:
        g = np.ones(3) / np.sqrt(3)
    rows, cols = image.shape[0] // cell, image.shape[1] // cell
    local = np.full((rows, cols, 3), np.nan)
    weight = np.zeros((rows, cols))
    energy = np.sqrt((grad * grad).sum(axis=2))
    floor = np.percentile(energy[ok], 25) if ok.any() else 0.0
    if rows and cols:
        m = _blocks(ok, cell)
        share = m.mean(axis=2)
        count = m.sum(axis=2)
        e = _blocks(energy, cell)
        # median of the usable pixels: unusable ones sort last as +inf
        ranked = np.sort(np.where(m, e, np.inf), axis=2)
        lo = np.take_along_axis(ranked, np.maximum(count - 1, 0)[..., None] // 2, axis=2)[..., 0]
        hi = np.take_along_axis(ranked, np.minimum(count // 2, cell * cell - 1)[..., None], axis=2)[..., 0]
        med = (lo + hi) / 2
        grad_b = _blocks(grad, cell)
        powered = np.zeros((rows, cols, 3))
        for c in range(3):
            powered[..., c] = np.where(m, np.power(grad_b[..., c].astype(np.float64), p), 0).sum(axis=2)
        with np.errstate(all="ignore"):
            est = np.power(powered / np.maximum(count, 1)[..., None], 1 / p)[..., ::-1]  # RGB
            norm = np.linalg.norm(est, axis=2)
            good = (share >= min_usable) & (count > 0) & (med >= floor) & (norm > 0)
            local[good] = est[good] / norm[good][:, None]
            weight[good] = share[good] * (np.where(m, e, 0).sum(axis=2)[good] / count[good])
    angle = angle_between(local, g[None, None, :])
    angle[~np.isfinite(local).all(axis=2)] = np.nan
    return IlluminantMap(cell, g, local, angle, weight)


def neighbour_contrast(angle_map: IlluminantMap, radius: int | None = None) -> np.ndarray:
    """Angle between each cell's light colour and the median of the cells in
    the window around it: large where a cell disagrees with its surroundings,
    which surface colours alone rarely cause over a whole region."""
    if radius is None:
        radius = max(2, 64 // angle_map.cell)
    loc = angle_map.local_rgb
    rows, cols = loc.shape[:2]
    out = np.full((rows, cols), np.nan)
    if not rows or not cols:
        return out
    valid = np.isfinite(loc).all(axis=2)
    padded = np.pad(np.where(valid[..., None], loc, np.nan), ((radius, radius), (radius, radius), (0, 0)), constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(padded, (2 * radius + 1, 2 * radius + 1), axis=(0, 1))
    win = win.reshape(rows, cols, 3, -1)
    count = np.isfinite(win[:, :, 0]).sum(axis=2)
    use = valid & (count >= 4)
    if use.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(win[use], axis=2)
        out[use] = angle_between(loc[use], med)
    return out


def value_render(values: np.ndarray, cell: int, shape: tuple[int, int], top: float | None = None) -> np.ndarray:
    """Heat map (BGR) of per cell values; unusable cells are black."""
    good = np.isfinite(values)
    if top is None:
        top = float(np.percentile(values[good], 99)) if good.any() else 1.0
    norm = np.zeros(values.shape, np.uint8)
    norm[good] = np.clip(values[good] / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)
    heat = cv.applyColorMap(norm, cv.COLORMAP_INFERNO)
    heat[~good] = 0
    rows, cols = values.shape
    big = cv.resize(heat, (cols * cell, rows * cell), interpolation=cv.INTER_NEAREST)
    full = np.zeros((shape[0], shape[1], 3), np.uint8)
    full[: big.shape[0], : big.shape[1]] = big
    return full


def score_map(image: np.ndarray, cell: int = 24) -> np.ndarray:
    """Per pixel disagreement (degrees) between each cell's light colour and its
    neighbours'; cells without an estimate get the median."""
    m = illuminant_map(image, cell=cell)
    c = neighbour_contrast(m)
    fill = float(np.nanmedian(c)) if np.isfinite(c).any() else 0.0
    c = np.where(np.isfinite(c), c, fill)
    big = np.kron(c, np.ones((cell, cell)))
    out = np.full(image.shape[:2], fill, np.float32)
    out[: big.shape[0], : big.shape[1]] = big
    return out


def colour_render(m: IlluminantMap, shape: tuple[int, int]) -> np.ndarray:
    """BGR image painting each cell with its light colour, saturation exaggerated
    so small differences show; unusable cells are mid gray."""
    rows, cols = m.angle.shape
    out = np.full((rows, cols, 3), 128, np.uint8)
    good = np.isfinite(m.angle)
    if good.any():
        rgb = m.local_rgb[good] / m.global_rgb  # relative to the global light
        rgb = rgb / rgb.mean(axis=1, keepdims=True)
        rgb = np.clip(128 + (rgb - 1) * 600, 0, 255)  # 1% shift -> 6 levels
        out[good] = rgb[:, ::-1].astype(np.uint8)
    big = cv.resize(out, (cols * m.cell, rows * m.cell), interpolation=cv.INTER_NEAREST)
    full = np.full((shape[0], shape[1], 3), 128, np.uint8)
    full[: big.shape[0], : big.shape[1]] = big
    return full
