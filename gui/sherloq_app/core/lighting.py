"""Light direction from the shading along occluding contours.

Where a smooth object turns away from the camera (its occluding contour, the
outline against the background), the surface normal lies in the image plane
and equals the outward normal of the outline. Under a distant light and a
matte (Lambertian) surface, the brightness just inside the outline is

    I(x) = R * max(N(x) . L, 0) + A

with N the 2D outline normal, L the light direction projected on the image
plane and A the ambient term. A few outline points with different normals
fix L and A by least squares. Objects photographed together share one light;
an object pasted from another photo usually brings its own. This is the 2D
method of M. K. Johnson and H. Farid, "Exposing digital forgeries by
detecting inconsistencies in lighting", ACM Multimedia and Security Workshop,
2005.

Implementation details are this tool's own: the brightness at the outline is
extrapolated linearly from samples 2 to 6 pixels inside (the outline pixel
itself mixes object and background) after each clicked point is moved to the
strongest edge within 4 pixels along its normal, points facing away from the light
(N . L < 0, attached shadow) are dropped and the fit repeated, and the
uncertainty of the angle comes from the covariance of the least squares
solution. Limits: only the direction in the image plane (not the elevation)
is measured; shiny, textured or strongly coloured surfaces, interreflections
and soft multiple lights bend the estimate; the outline must cover a wide
range of normals (at least about 90 degrees) to constrain L.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

INNER = (2.0, 3.0, 4.0, 5.0, 6.0)  # sampling depths inside the outline, pixels
STEP = 2.0  # spacing of outline samples, pixels
SNAP = 4.0  # outline points move to the strongest edge within this many pixels
MIN_SPAN = 60.0  # outline normals must span this many degrees
TOLERANCE = 25.0  # default angle (degrees) beyond which two contours disagree


def _luminance(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 3:
        img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def resample(points, step: float = STEP) -> np.ndarray:
    """Points evenly spaced along a polyline (a dense outline from a few clicks)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 2:
        return p
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return p[:1]
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def normals(points: np.ndarray, smooth: int = 3) -> np.ndarray:
    """Unit normals of a polyline, pointing to its left (x right, y down)."""
    p = np.asarray(points, np.float64)
    if len(p) < 2:
        return np.zeros_like(p)
    t = np.gradient(p, axis=0)
    if smooth > 1 and len(p) > smooth:
        k = np.ones(smooth) / smooth
        t = np.stack([np.convolve(np.pad(t[:, i], smooth // 2, mode="edge"), k, "valid") for i in range(2)], 1)[: len(p)]
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    return np.stack([t[:, 1], -t[:, 0]], 1)


def outward_side(points) -> float:
    """+1 when the object lies to the right of the drawn polyline (outward
    normals are the left normals), -1 when it lies to the left. An occluding
    contour bulges away from the object, so the object is on the concave
    side, towards the chord between the first and last points; for a closed
    outline, towards its centroid."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 1.0
    q = resample(p)
    length = float(np.hypot(*np.diff(p, axis=0).T).sum())
    closed = np.hypot(*(p[0] - p[-1])) < 0.2 * length
    centre = q.mean(0) if closed else (p[0] + p[-1]) / 2
    right = -normals(q, 1)
    score = float(np.sum(np.einsum("ij,ij->i", right, centre - q)))
    return 1.0 if score >= 0 else -1.0


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = cv.remap(
        img, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return m.reshape(-1).astype(np.float64)


@dataclass
class Contour:
    points: list  # clicked polyline in image pixels
    flip: bool = False  # object on the other side than guessed

    def outward(self) -> tuple[np.ndarray, np.ndarray]:
        q = resample(self.points)
        n = normals(q)
        sign = outward_side(self.points) * (-1 if self.flip else 1)
        return q, n * sign


@dataclass
class LightEstimate:
    angle: float  # degrees, image plane: 0 = light from the right, 90 = from the top
    sigma: float  # one standard deviation of the angle, degrees
    strength: float  # R |L|
    ambient: float
    residual: float  # rms fit error, grey levels
    span: float  # range of normal directions used, degrees
    used: int  # points in the final fit
    ok: bool
    note: str = ""
    samples: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    directions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    intensity: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def vector(self) -> np.ndarray:
        """Unit direction towards the light in image coordinates (y down)."""
        a = np.radians(self.angle)
        return np.array([np.cos(a), -np.sin(a)])


def _span(directions: np.ndarray) -> float:
    if len(directions) < 2:
        return 0.0
    a = np.sort(np.arctan2(directions[:, 1], directions[:, 0]))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
    return float(np.degrees(2 * np.pi - gaps.max()))


def snap(gray: np.ndarray, points: np.ndarray, outward: np.ndarray, reach: float = SNAP) -> np.ndarray:
    """Move every outline point along its normal to the strongest edge within
    ``reach`` pixels (clicks are rarely exactly on the outline), with the
    shifts median smoothed along the outline."""
    if len(points) == 0 or reach <= 0:
        return points
    offs = np.arange(-reach, reach + 0.25, 0.5)
    prof = np.stack([_bilinear(gray, points[:, 0] + o * outward[:, 0], points[:, 1] + o * outward[:, 1]) for o in offs], 1)
    grad = np.abs(np.diff(prof, axis=1))
    best = (offs[:-1] + offs[1:])[grad.argmax(1)] / 2
    k = min(7, len(best) // 2 * 2 + 1)
    if k >= 3:
        pad = np.pad(best, k // 2, mode="edge")
        best = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), 1)
    return points + best[:, None] * outward


def boundary_intensity(gray: np.ndarray, points: np.ndarray, outward: np.ndarray) -> np.ndarray:
    """Brightness at each outline point, extrapolated linearly from samples inside."""
    depths = np.asarray(INNER)
    vals = np.stack(
        [_bilinear(gray, points[:, 0] - d * outward[:, 0], points[:, 1] - d * outward[:, 1]) for d in depths], 1
    )
    # least squares line through (depth, value), evaluated at depth 0
    dm = depths.mean()
    slope = ((depths - dm) * (vals - vals.mean(1, keepdims=True))).sum(1) / ((depths - dm) ** 2).sum()
    return vals.mean(1) - slope * dm


def estimate(image: np.ndarray, contour: Contour, gray: np.ndarray | None = None) -> LightEstimate:
    g = _luminance(image) if gray is None else gray
    q, n = contour.outward()
    if len(q) < 6:
        return LightEstimate(0, 180, 0, 0, 0, 0, len(q), False, "outline too short")
    h, w = g.shape
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    q, n = q[inside], n[inside]
    q = snap(g, q, n)
    intensity = boundary_intensity(g, q, n)
    # image y points down; work with y up so angles read counterclockwise
    nu = np.stack([n[:, 0], -n[:, 1]], 1)
    use = np.ones(len(q), bool)
    sol = None
    for _ in range(4):
        if use.sum() < 4:
            break
        m = np.column_stack([nu[use], np.ones(use.sum())])
        sol, *_ = np.linalg.lstsq(m, intensity[use], rcond=None)
        lit = nu @ sol[:2] > -0.05 * np.hypot(*sol[:2])  # drop the attached shadow
        if np.array_equal(lit, use):
            break
        use = lit
    span = _span(nu[use]) if use.any() else 0.0
    base = dict(samples=q, directions=n, intensity=intensity)
    if sol is None or use.sum() < 4:
        return LightEstimate(0, 180, 0, 0, 0, span, int(use.sum()), False, "too few lit points", **base)
    m = np.column_stack([nu[use], np.ones(use.sum())])
    r = intensity[use] - m @ sol
    dof = max(int(use.sum()) - 3, 1)
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.pinv(m.T @ m)
    lx, ly = sol[:2]
    strength = float(np.hypot(lx, ly))
    angle = float(np.degrees(np.arctan2(ly, lx)))
    # angle variance by the delta method; samples along a dense outline are
    # correlated, so the count is reduced to independent pieces (about 8 px)
    grad = np.array([-ly, lx]) / max(strength**2, 1e-12)
    var = float(grad @ cov[:2, :2] @ grad) * (8.0 / STEP)
    sigma = float(np.degrees(np.sqrt(max(var, 0))))
    note = ""
    ok = True
    if span < MIN_SPAN:
        ok, note = False, f"outline normals span only {span:.0f}°, need {MIN_SPAN:.0f}°"
    elif strength < 2:
        ok, note = False, "no shading across the outline"
    return LightEstimate(
        angle, min(sigma, 180.0), strength, float(sol[2]), float(np.sqrt(s2)), span, int(use.sum()), ok, note, **base
    )


def angle_difference(a: float, b: float) -> float:
    return float(abs((a - b + 180) % 360 - 180))


@dataclass
class Consistency:
    reference: float | None  # robust common angle of the usable contours
    deviations: list[float]  # per contour, degrees (nan when unusable)
    outliers: list[int]
    tolerance: float

    @property
    def consistent(self) -> bool:
        return not self.outliers


def consistency(estimates: list[LightEstimate], tolerance: float = TOLERANCE) -> Consistency:
    """The common light direction (circular median of the usable contours)
    and the contours that depart from it by more than the tolerance plus
    twice their own uncertainty."""
    good = [i for i, e in enumerate(estimates) if e.ok]
    dev = [float("nan")] * len(estimates)
    if len(good) < 2:
        return Consistency(estimates[good[0]].angle if good else None, dev, [], tolerance)
    angles = [estimates[i].angle for i in good]
    # circular median: the angle with the smallest total distance to the others
    ref = min(angles, key=lambda a: sum(angle_difference(a, b) for b in angles))
    outliers = []
    for i in good:
        d = angle_difference(estimates[i].angle, ref)
        dev[i] = d
        if d > tolerance + 2 * estimates[i].sigma:
            outliers.append(i)
    if len(outliers) * 2 >= len(good):  # no majority: report every pair as disagreeing
        outliers = [i for i in good if dev[i] > tolerance + 2 * estimates[i].sigma]
    return Consistency(ref, dev, outliers, tolerance)
