"""Light direction from the specular highlight on the eye.

The cornea is a nearly spherical mirror. A light source shows on it as a
small highlight where the surface normal bisects the directions to the
light and to the camera, so the highlight's position on the cornea gives the
light's 3D direction: L = 2 (N . V) N - V. People photographed together see
the same lights; a face pasted from another photo usually brings highlights
that point elsewhere. This follows M. K. Johnson and H. Farid, "Exposing
digital forgeries through specular highlights on the eye", Information
Hiding 2007.

Geometry (orthographic camera, V = (0, 0, 1) towards the camera, x right,
y up): the limbus (iris edge) is a circle of radius 5.8 mm on the cornea, a
sphere of radius 7.8 mm whose centre lies behind the limbus centre along
the eye's optical axis. The limbus, fitted as an ellipse from clicked
points, gives the image scale (its semi major axis) and the eye's
orientation (its axis ratio is the cosine of the tilt from the camera
direction). The tilt's sign along the minor axis cannot be told from one
ellipse, so a tilted eye has two candidate lights; the consistency check
takes the candidate that agrees best. Ellipses rounder than 0.9 are taken
as facing the camera, since click noise alone fakes small tilts. Eye sizes,
the spherical cornea and the orthographic camera are approximations. On
simulated eyes with an iris radius of 20 pixels and 0.5 pixel click error
the light comes out within a median 3 degrees when the eyes face the
camera and 8 degrees when gazes vary by up to 8 degrees.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

LIMBUS_MM = 5.8
CORNEA_MM = 7.8
FRONTAL = 0.9  # ellipses rounder than this are treated as facing the camera (click noise fakes small tilts)
TOLERANCE = 25.0  # degrees


@dataclass
class Ellipse:
    centre: tuple[float, float]
    a: float  # semi major axis, pixels
    b: float  # semi minor axis
    angle: float  # direction of the major axis, degrees, image coordinates


def fit_limbus(points) -> Ellipse | None:
    """Ellipse through five or more points, a circle through three or four."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return None
    if len(p) >= 5:
        (cx, cy), (w, h), ang = cv.fitEllipse(p.astype(np.float32))
        a, b = max(w, h) / 2, min(w, h) / 2
        angle = ang if w >= h else ang + 90
        if not np.isfinite(a) or a <= 0:
            return None
        return Ellipse((float(cx), float(cy)), float(a), float(b), float(angle % 180))
    # algebraic circle fit: x^2 + y^2 + D x + E y + F = 0
    m = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    rhs = -(p[:, 0] ** 2 + p[:, 1] ** 2)
    (d, e, f), *_ = np.linalg.lstsq(m, rhs, rcond=None)
    cx, cy = -d / 2, -e / 2
    r2 = cx * cx + cy * cy - f
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    return Ellipse((float(cx), float(cy)), r, r, 0.0)


def _gazes(e: Ellipse) -> list[np.ndarray]:
    """Unit optical axis candidates (x right, y up, z towards the camera)."""
    ratio = min(e.b / e.a, 1.0)
    if ratio >= FRONTAL:
        return [np.array([0.0, 0.0, 1.0])]
    tilt = np.arccos(ratio)
    minor = np.radians(e.angle + 90)  # image direction of the minor axis (y down)
    d = np.array([np.cos(minor), -np.sin(minor)])  # to y up
    out = []
    for s in (1, -1):
        g = np.array([s * np.sin(tilt) * d[0], s * np.sin(tilt) * d[1], np.cos(tilt)])
        out.append(g / np.linalg.norm(g))
    return out


def light_from(e: Ellipse, highlight, gaze: np.ndarray) -> np.ndarray | None:
    """Light direction for one optical axis candidate; None when the
    highlight is off the cornea."""
    scale = e.a / LIMBUS_MM  # pixels per mm
    radius = CORNEA_MM * scale
    depth = np.sqrt(CORNEA_MM**2 - LIMBUS_MM**2) * scale
    limbus = np.array([e.centre[0], -e.centre[1], 0.0])
    centre = limbus - gaze * depth
    hx, hy = highlight[0], -highlight[1]
    dx, dy = hx - centre[0], hy - centre[1]
    rest = radius**2 - dx * dx - dy * dy
    if rest < 0:
        return None
    n = np.array([dx, dy, np.sqrt(rest)]) / radius  # the visible (front) side
    v = np.array([0.0, 0.0, 1.0])
    l = 2 * n.dot(v) * n - v
    return l / np.linalg.norm(l)


def angles(l: np.ndarray) -> tuple[float, float]:
    """Azimuth in the image plane (0 = right, 90 = up) and elevation towards
    the camera (90 = straight from the camera), degrees."""
    return float(np.degrees(np.arctan2(l[1], l[0]))), float(np.degrees(np.arcsin(np.clip(l[2], -1, 1))))


@dataclass
class Eye:
    limbus: list  # clicked iris edge points
    highlight: tuple | None = None
    name: str = ""


@dataclass
class EyeLight:
    ellipse: Ellipse | None
    candidates: list = field(default_factory=list)  # one or two unit light vectors
    ok: bool = False
    note: str = ""


def estimate(eye: Eye) -> EyeLight:
    e = fit_limbus(eye.limbus)
    if e is None:
        return EyeLight(None, [], False, "mark at least three points on the iris edge")
    if eye.highlight is None:
        return EyeLight(e, [], False, "mark the highlight")
    cands = [l for g in _gazes(e) if (l := light_from(e, eye.highlight, g)) is not None]
    if not cands:
        return EyeLight(e, [], False, "highlight outside the cornea")
    return EyeLight(e, cands, True, "two candidates (eye tilted)" if len(cands) > 1 else "")


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


@dataclass
class EyeCheck:
    reference: np.ndarray | None
    chosen: list  # per eye: the candidate closest to the reference (or None)
    deviation: list  # degrees, nan when unusable
    outliers: list
    tolerance: float


def consistency(lights: list[EyeLight], tolerance: float = TOLERANCE) -> EyeCheck:
    """Common light: the candidate (over all eyes) with the smallest summed
    angle to the closest candidate of every other eye; eyes farther than the
    tolerance are outliers."""
    usable = [i for i, x in enumerate(lights) if x.ok]
    chosen = [None] * len(lights)
    dev = [float("nan")] * len(lights)
    if not usable:
        return EyeCheck(None, chosen, dev, [], tolerance)
    best, best_cost = None, np.inf
    for i in usable:
        for c in lights[i].candidates:
            cost = sum(min(angle_between(c, d) for d in lights[j].candidates) for j in usable if j != i)
            if cost < best_cost:
                best, best_cost = c, cost
    # refine: mean of the closest candidates of the inliers
    picks = {j: min(lights[j].candidates, key=lambda d: angle_between(best, d)) for j in usable}
    close = [picks[j] for j in usable if angle_between(best, picks[j]) <= tolerance]
    if close:
        m = np.mean(close, 0)
        best = m / np.linalg.norm(m)
    outliers = []
    for j in usable:
        pick = min(lights[j].candidates, key=lambda d: angle_between(best, d))
        chosen[j] = pick
        dev[j] = angle_between(best, pick)
        if dev[j] > tolerance and len(usable) > 1:
            outliers.append(j)
    return EyeCheck(best, chosen, dev, outliers, tolerance)
