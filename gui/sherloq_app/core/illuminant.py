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

from dataclasses import dataclass

import cv2 as cv
import numpy as np

SATURATED = 250  # pixels at or above this in any channel are clipped
DARK = 12  # pixels whose brightest channel is below this carry only noise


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


def usable(image: np.ndarray) -> np.ndarray:
    """Pixels neither clipped (nor next to a clipped one) nor too dark."""
    clipped = (image.max(axis=2) >= SATURATED).astype(np.uint8)
    clipped = cv.dilate(clipped, np.ones((5, 5), np.uint8))
    return (clipped == 0) & (image.max(axis=2) >= DARK)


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
    f = np.log(image.astype(np.float32) + 1.0)
    c = np.abs(cv.GaussianBlur(cv.Laplacian(f, cv.CV_32F, ksize=3), (0, 0), sigma))
    mean = c.mean(axis=2)
    gi = c.std(axis=2) / (mean + 1e-6)
    gi[mean < 0.02] = np.inf  # no local contrast: no information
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
    rgb = image[..., ::-1].astype(np.float64)
    finite = np.isfinite(gi)
    if finite.sum() > 100:
        thr = np.percentile(gi[finite], 100 * grey_share)
        sel = finite & (gi <= thr)
        g = rgb[sel].mean(axis=0)
    else:
        g = np.ones(3)
    g = g / np.linalg.norm(g)
    rows, cols = image.shape[0] // cell, image.shape[1] // cell
    local = np.full((rows, cols, 3), np.nan)
    weight = np.zeros((rows, cols))
    need = max(8, int(grey_share * cell * cell * 0.5))
    for i in range(rows):
        for j in range(cols):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            if ok[sl].mean() < min_usable:
                continue
            gc = gi[sl].ravel()
            fin = np.isfinite(gc)
            if fin.sum() < need:
                continue
            k = max(need, int(grey_share * fin.sum()))
            idx = np.argpartition(np.where(fin, gc, np.inf), k - 1)[:k]
            est = rgb[sl].reshape(-1, 3)[idx].mean(axis=0)
            n = np.linalg.norm(est)
            if n == 0:
                continue
            local[i, j] = est / n
            weight[i, j] = 1.0 / (1e-3 + float(np.mean(gc[idx])))  # greyer cells are more trustworthy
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
    energy = np.linalg.norm(grad, axis=2)
    floor = np.percentile(energy[ok], 25) if ok.any() else 0.0
    for i in range(rows):
        for j in range(cols):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            m = ok[sl]
            share = m.mean()
            if share < min_usable:
                continue
            e_cell = energy[sl][m]
            if np.median(e_cell) < floor:  # flat cell: the estimate is mostly noise
                continue
            est = _estimate(grad[sl], m, p)
            if est is None:
                continue
            local[i, j] = est
            weight[i, j] = share * float(np.mean(e_cell))
    angle = angle_between(local, g[None, None, :])
    angle[~np.isfinite(local).all(axis=2)] = np.nan
    return IlluminantMap(cell, g, local, angle, weight)


def neighbour_contrast(angle_map: IlluminantMap, radius: int | None = None) -> np.ndarray:
    """Angle between each cell's light colour and the median of the cells
    around it (excluding itself): large where a cell disagrees with its
    surroundings, which surface colours alone rarely cause over a whole region."""
    if radius is None:
        radius = max(2, 64 // angle_map.cell)
    loc = angle_map.local_rgb
    rows, cols = loc.shape[:2]
    out = np.full((rows, cols), np.nan)
    for i in range(rows):
        for j in range(cols):
            if not np.isfinite(loc[i, j]).all():
                continue
            nb = loc[max(0, i - radius) : i + radius + 1, max(0, j - radius) : j + radius + 1].reshape(-1, 3)
            nb = nb[np.isfinite(nb).all(axis=1)]
            if len(nb) < 4:
                continue
            med = np.median(nb, axis=0)
            out[i, j] = float(angle_between(loc[i, j], med))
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
