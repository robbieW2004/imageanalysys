"""Heights of objects standing on the ground, from one photo.

With the ground plane's vanishing line (the horizon) and the vertical
vanishing point, the height of anything standing on the ground follows from
its base and top in the image, up to one scale shared by the whole photo
(A. Criminisi, I. Reid and A. Zisserman, "Single View Metrology", IJCV
40(2), 2000):

    alpha * Z = -|b x t| / ((l . b) |v x t|)

with b and t the homogeneous base and top points, l the horizon scaled to
unit normal and v the vertical vanishing point. One object of known height
fixes alpha; without one, heights are given in units of the camera height
(an object as tall as the camera reaches the horizon). People of normal
size standing on the same floor must come out between about 1.5 and 2 m;
someone pasted in at the wrong scale or on the wrong spot does not.

Uncertainty: every click is perturbed by the stated tolerance (Gaussian,
Monte Carlo) and the spread of the result is reported.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLES = 400


def _h(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1)


def line_through(a, b) -> np.ndarray:
    return np.cross(_h(a), _h(b))


def vanishing_point(segments) -> np.ndarray:
    """Least squares intersection of two or more segments ((x1, y1), (x2, y2)):
    the smallest right singular vector of the stacked normalized lines."""
    lines = []
    for a, b in segments:
        l = line_through(a, b)
        lines.append(l / max(np.hypot(l[0], l[1]), 1e-12))
    if len(lines) < 2:
        return np.array([0.0, 1.0, 0.0])
    v = np.linalg.svd(np.asarray(lines))[2][-1]
    if v[2] < 0 or (abs(v[2]) < 1e-12 and v[1] < 0):
        v = -v
    return v


def _norm(p):
    return p / p[..., 2:3]


def _height(l, v, b, t):
    """alpha * Z (Criminisi et al.) for base and top points with w = 1; works
    on broadcast arrays (..., 3)."""
    lb = np.einsum("...i,...i->...", l, b) / np.linalg.norm(l, axis=-1)
    return -np.linalg.norm(np.cross(b, t), axis=-1) / (lb * np.linalg.norm(np.cross(v, t), axis=-1))


def _relative(l, v, b, t):
    """Height in units of the camera height. The vertical through the base
    meets the horizon at camera height, so Z / Zc = alpha Z(t) / alpha Z(h)."""
    b, t = _norm(b), _norm(t)
    h = _norm(np.cross(np.cross(b, v), l))
    # the ground lies below the horizon, so "up" from the base points towards h
    up = np.sign(np.einsum("...i,...i->...", (t - b)[..., :2], (h - b)[..., :2]))
    return up * _height(l, v, b, t) / _height(l, v, b, h)


@dataclass
class Scene:
    horizon: tuple  # two image points on the horizon
    verticals: list = field(default_factory=list)  # vertical segments; none: straight down, at infinity
    tolerance: float = 2.0  # click error, pixels

    def lines(self, rng=None, n=0):
        """Horizon line and vertical vanishing point, optionally n perturbed draws."""
        if n == 0:
            return line_through(*self.horizon), vanishing_point(self.verticals) if len(self.verticals) >= 2 else np.array([0.0, 1.0, 0.0])
        ls, vs = [], []
        for _ in range(n):
            a, b = (np.asarray(p) + rng.normal(0, self.tolerance, 2) for p in self.horizon)
            ls.append(line_through(a, b))
            if len(self.verticals) >= 2:
                segs = [tuple(np.asarray(p) + rng.normal(0, self.tolerance, 2) for p in s) for s in self.verticals]
                vs.append(vanishing_point(segs))
            else:
                vs.append(np.array([0.0, 1.0, 0.0]))
        return np.asarray(ls), np.asarray(vs)


@dataclass
class Measure:
    base: tuple
    top: tuple
    name: str = ""


@dataclass
class Result:
    relative: float  # height / camera height
    relative_sd: float
    height: float | None  # in the reference's units, when a reference is set
    height_sd: float | None
    valid: bool
    note: str = ""


def measure(scene: Scene, items: list[Measure], reference: int | None = None, reference_height: float = 1.0, seed: int = 0) -> list[Result]:
    if not items:
        return []
    rng = np.random.default_rng(seed)
    l0, v0 = scene.lines()
    ls, vs = scene.lines(rng, SAMPLES)
    out = []
    rel_draws = []
    for it in items:
        b = _h(np.asarray(it.base) + rng.normal(0, scene.tolerance, (SAMPLES, 2)))
        t = _h(np.asarray(it.top) + rng.normal(0, scene.tolerance, (SAMPLES, 2)))
        with np.errstate(all="ignore"):
            rel = _relative(ls, vs, b, t)
            r0 = float(_relative(l0, v0, _h(np.asarray(it.base, float)), _h(np.asarray(it.top, float))))
        rel_draws.append(rel)
        valid = bool(np.isfinite(r0) and r0 > 0)
        note = "" if valid else "the top must be above the base"
        out.append(Result(r0, float(np.nanstd(rel)), None, None, valid, note))
    if reference is not None and 0 <= reference < len(items) and out[reference].valid:
        ref = rel_draws[reference]
        for i, r in enumerate(out):
            ratio = rel_draws[i] / ref * reference_height
            r.height = float(out[i].relative / out[reference].relative * reference_height)
            r.height_sd = float(np.nanstd(ratio)) if i != reference else 0.0
    return out


def outliers(results: list[Result], low: float, high: float, use_height: bool = True) -> list[int]:
    """Items whose height (or relative height) lies outside [low, high] by
    more than twice its uncertainty."""
    bad = []
    for i, r in enumerate(results):
        if not r.valid:
            continue
        val, sd = (r.height, r.height_sd) if use_height and r.height is not None else (r.relative, r.relative_sd)
        if val + 2 * sd < low or val - 2 * sd > high:
            bad.append(i)
    return bad
