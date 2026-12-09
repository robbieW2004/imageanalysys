"""Lens distortion consistency from edges that are straight in the scene.

Every lens bends straight lines by an amount that grows with the distance
from the optical centre. With the one parameter division model (A. W.
Fitzgibbon, "Simultaneous linear estimation of multiple view geometry and
lens distortion", CVPR 2001) a distorted point p maps to the undistorted
point c + (p - c) / (1 + k r^2), r being its distance from the centre c in
units of the half diagonal. One coefficient k holds for the whole photo, so
every straight edge in it, wherever it lies, must straighten with the same k.
An edge pasted from another photo, from another place in the frame or from a
different lens, carries curvature that does not belong where it now lies and
asks for its own k.

The user marks points along edges that are straight in the world (building
edges, door frames, poles, horizons). For each edge, k is the value that
makes its points most collinear (a one dimensional search; the error is
the clicked points' distance, in pixels, from the straightened line mapped
back into the photo, which is where the click noise is); its uncertainty comes from Monte Carlo resampling of the clicks
with the click noise. The edges are combined by inverse variance weighting,
and edges whose k disagrees with the others beyond the tolerance (in
standard deviations) are flagged. Edges near the centre or short edges bend
too little to tell anything and get wide intervals; long edges far from the
centre carry the evidence. A cropped photo has its centre elsewhere; the
optical centre can then be searched as well, given enough edges.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

K_RANGE = (-0.6, 0.6)  # coefficients searched (division model, radius in half diagonals)
CLICK_SD = 1.0  # click noise, pixels
SAMPLES = 300  # Monte Carlo draws per edge
TOLERANCE = 3.0  # flag edges this many combined sd away from the others
MIN_POINTS = 3


@dataclass
class Edge:
    points: list[tuple[float, float]]
    name: str = ""


@dataclass
class EdgeFit:
    k: float
    sd: float
    rms: float  # residual distance to the straightened line, pixels
    curvature_px: float  # how far the clicked points bow from their chord, pixels
    ok: bool = True
    note: str = ""


@dataclass
class DistortionCheck:
    fits: list[EdgeFit]
    k: float  # combined
    sd: float
    centre: tuple[float, float]
    flagged: list[int] = field(default_factory=list)
    z: list[float] = field(default_factory=list)  # per edge, distance from the others in sd
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        good = [f for f in self.fits if f.ok]
        if not good:
            return "Mark at least one straight edge with 3 or more points (5 or more along long edges is better)."
        kind = "barrel" if self.k < 0 else "pincushion"
        txt = f"Combined distortion k = {self.k:+.4f} ± {self.sd:.4f} ({kind} for k {'<' if self.k < 0 else '>'} 0) from {len(good)} edge(s)."
        if len(good) < 2:
            return txt + " Mark more edges to compare them."
        if self.flagged:
            names = ", ".join(str(i + 1) for i in self.flagged)
            return txt + f" Edge(s) {names} need a different distortion than the rest: bent for another place or another lens."
        return txt + " All edges agree."


def _norm(width: int, height: int) -> float:
    return float(np.hypot(width, height)) / 2


def undistort(points: np.ndarray, k: float, centre: tuple[float, float], scale: float) -> np.ndarray:
    d = (points - centre) / scale
    r2 = (d * d).sum(-1, keepdims=True)
    return np.asarray(centre) + d / (1 + k * r2) * scale


def distort(points: np.ndarray, k: float, centre: tuple[float, float], scale: float) -> np.ndarray:
    """Inverse of undistort (for simulation and drawing): solves r_u = r_d / (1 + k r_d^2) for r_d."""
    u = (points - centre) / scale
    ru = np.hypot(u[..., 0], u[..., 1])
    if abs(k) < 1e-12:
        rd = ru
    else:
        # k ru rd^2 - rd + ru = 0, the root that tends to ru as k -> 0
        disc = np.maximum(1 - 4 * k * ru * ru, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rd = np.where(ru > 1e-12, (1 - np.sqrt(disc)) / (2 * k * np.where(ru > 1e-12, ru, 1)), 0)
    ratio = np.where(ru > 1e-12, rd / np.where(ru > 1e-12, ru, 1), 1)
    return np.asarray(centre) + u * ratio[..., None] * scale


def _line_residual(p: np.ndarray) -> float:
    """RMS distance of points from their total least squares line."""
    q = p - p.mean(0)
    return float(np.sqrt(np.linalg.svd(q, compute_uv=False)[-1] ** 2 / len(p)))


def _cost(p: np.ndarray, k: float, centre, scale) -> float:
    return _line_residual(undistort(p, k, centre, scale))


def _costs(points: np.ndarray, ks: np.ndarray, centre, scale) -> np.ndarray:
    """For every k at once: undistort, fit the best line (total least squares),
    project the points onto it and map them back into the photo; the RMS
    distance from the clicked points there, in pixels (where the click noise
    is). points (..., n, 2), ks (K,) -> (..., K)."""
    c = np.asarray(centre, float)
    d = (points - c) / scale
    r2 = (d * d).sum(-1)
    kk = ks[:, None, None]
    u = d[..., None, :, :] / (1 + kk * r2[..., None, :, None])  # (..., K, n, 2)
    m = u.mean(-2, keepdims=True)
    q = u - m
    sxx = (q[..., 0] ** 2).sum(-1)
    syy = (q[..., 1] ** 2).sum(-1)
    sxy = (q[..., 0] * q[..., 1]).sum(-1)
    theta = 0.5 * np.arctan2(2 * sxy, sxx - syy)  # direction of the line
    dirv = np.stack([np.cos(theta), np.sin(theta)], -1)[..., None, :]  # (..., K, 1, 2)
    proj = m + (q * dirv).sum(-1, keepdims=True) * dirv
    # distort the projections back: r_d = (1 - sqrt(1 - 4 k r_u^2)) / (2 k r_u)
    ru = np.sqrt((proj * proj).sum(-1))  # (..., K, n)
    kr = ks[:, None] * ru
    disc = np.maximum(1 - 4 * kr * ru, 0)
    small = np.abs(kr) < 1e-9
    rd = np.where(small, ru, (1 - np.sqrt(disc)) / (2 * np.where(small, 1, kr)))
    back = proj * (rd / np.maximum(ru, 1e-12))[..., None]
    err = ((back - d[..., None, :, :]) ** 2).sum(-1).mean(-1)
    # where no real inverse exists (folded), the fit is invalid
    err = np.where((1 - 4 * kr * ru).min(-1) < 0, np.inf, err)
    return np.sqrt(err) * scale


GRID = np.linspace(K_RANGE[0], K_RANGE[1], 241)


def fit_k(points: np.ndarray, centre, scale) -> np.ndarray | float:
    """The k that makes the points most collinear: a fine grid, refined by a
    parabola through the best three. points (n, 2) or (S, n, 2)."""
    c = _costs(points, GRID, centre, scale) ** 2
    i = np.clip(np.argmin(c, -1), 1, len(GRID) - 2)
    take = lambda j: np.take_along_axis(c, np.asarray(j)[..., None], -1)[..., 0]
    c0, c1, c2 = take(i - 1), take(i), take(i + 1)
    den = c0 - 2 * c1 + c2
    off = np.where(den > 1e-18, 0.5 * (c0 - c2) / np.where(den > 1e-18, den, 1), 0.0)
    k = GRID[i] + np.clip(off, -1, 1) * (GRID[1] - GRID[0])
    return float(k) if np.ndim(k) == 0 else k


def fit_edge(edge: Edge, width: int, height: int, centre=None, click_sd: float = CLICK_SD, seed: int = 0) -> EdgeFit:
    p = np.asarray(edge.points, float)
    if len(p) < MIN_POINTS:
        return EdgeFit(0.0, np.inf, 0.0, 0.0, False, f"needs {MIN_POINTS} points")
    centre = centre or (width / 2, height / 2)
    scale = _norm(width, height)
    k = fit_k(p, centre, scale)
    rng = np.random.default_rng(seed)
    draws = fit_k(p[None] + rng.normal(0, click_sd, (SAMPLES,) + p.shape), centre, scale)
    sd = float(np.std(draws))
    # bow: largest distance of a point from the chord between the end points
    a, b = p[0], p[-1]
    t = b - a
    n = np.array([-t[1], t[0]]) / max(np.hypot(*t), 1e-9)
    bow = float(np.max(np.abs((p - a) @ n)))
    rms = _cost(p, k, centre, scale)
    fit = EdgeFit(k, sd, rms, bow)
    if rms > 3 * click_sd:
        fit.note = "points do not lie on one smooth curve (not a straight edge, or a mis-click)"
    return fit


def check(edges: list[Edge], width: int, height: int, centre=None, tolerance: float = TOLERANCE, click_sd: float = CLICK_SD) -> DistortionCheck:
    centre = centre or (width / 2, height / 2)
    fits = [fit_edge(e, width, height, centre, click_sd, seed=i) for i, e in enumerate(edges)]
    good = [i for i, f in enumerate(fits) if f.ok and np.isfinite(f.sd)]
    res = DistortionCheck(fits, 0.0, np.inf, centre)
    if not good:
        return res
    w = np.array([1 / max(fits[i].sd, 1e-6) ** 2 for i in good])
    ks = np.array([fits[i].k for i in good])
    res.k = float((w * ks).sum() / w.sum())
    res.sd = float(1 / np.sqrt(w.sum()))
    res.z = [0.0] * len(fits)
    if len(good) < 2:
        return res
    # each edge against the combination of the others, the worst disagreeing
    # edge removed and the rest compared again, as long as a majority remains
    # (an edge that does not belong must not pull the reference of the others)
    keep = list(good)
    while True:
        z = _leave_one_out(fits, keep)
        worst = max(keep, key=lambda i: abs(z[i]))
        if abs(z[worst]) <= tolerance or len(keep) - 1 < max(2, len(good) // 2 + 1):
            break
        keep.remove(worst)
        res.flagged.append(worst)
    # final scores: kept edges against the other kept ones, flagged ones against all kept
    wk = np.array([1 / max(fits[i].sd, 1e-6) ** 2 for i in keep])
    kk = np.array([fits[i].k for i in keep])
    res.k = float((wk * kk).sum() / wk.sum())
    res.sd = float(1 / np.sqrt(wk.sum()))
    z = _leave_one_out(fits, keep)
    for i in good:
        if i in keep:
            res.z[i] = z[i]
        else:
            res.z[i] = float((fits[i].k - res.k) / np.sqrt(fits[i].sd ** 2 + res.sd ** 2))
    res.flagged.sort()
    if len(keep) - 1 < max(2, len(good) // 2 + 1) and any(abs(res.z[i]) > tolerance for i in keep):
        res.notes.append(
            "The edges disagree among themselves without a clear majority: check that they are straight in the "
            "world, or search the optical centre if the photo may be cropped."
        )
    return res


def _leave_one_out(fits: list[EdgeFit], idx: list[int]) -> dict[int, float]:
    w = np.array([1 / max(fits[i].sd, 1e-6) ** 2 for i in idx])
    ks = np.array([fits[i].k for i in idx])
    out = {}
    for j, i in enumerate(idx):
        wo = np.delete(w, j)
        ko = float((wo * np.delete(ks, j)).sum() / wo.sum())
        out[i] = float((ks[j] - ko) / np.sqrt(fits[i].sd ** 2 + 1 / wo.sum()))
    return out


def search_centre(edges: list[Edge], width: int, height: int, steps: int = 9, span: float = 0.3) -> tuple[float, float]:
    """Optical centre that best explains all edges with one k (for cropped photos):
    grid search over a span of the image size around the image centre."""
    best, where = np.inf, (width / 2, height / 2)
    scale = _norm(width, height)
    pts = [np.asarray(e.points, float) for e in edges if len(e.points) >= MIN_POINTS]
    if len(pts) < 3:
        return where
    for cy in np.linspace(height * (0.5 - span), height * (0.5 + span), steps):
        for cx in np.linspace(width * (0.5 - span), width * (0.5 + span), steps):
            c = (cx, cy)
            ks = np.linspace(*K_RANGE, 121)
            cost = float(np.min(sum(_costs(p, ks, c, scale) ** 2 for p in pts)))
            if cost < best:
                best, where = cost, c
    return where
