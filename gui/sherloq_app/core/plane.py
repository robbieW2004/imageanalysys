"""Metric rectification of a plane from one rectangle of known shape.

Four image corners of a rectangle on a plane (a sign, a door, a sheet of
paper, a license plate, a floor tile) fix the homography between the plane
and the image. Inverting it gives a fronto-parallel view of the plane, real
distances between points on it, and real angles (D. Liebowitz and
A. Zisserman, "Metric rectification for perspective images of planes",
CVPR 1998).

When only the width is known, the aspect ratio of the rectangle follows from
the homography with square pixels and the principal point at the image
centre: with h1, h2 the first two columns of the homography of the unit
square (centred coordinates) and w = diag(1, 1, f^2) the image of the
absolute conic,

    h1^T w h2 = 0          gives f (unless the EXIF focal length is used)
    W / H = sqrt(h1^T w h1 / h2^T w h2).

Forensic use: text and graphics on one plane share its homography. Anything
pasted onto a sign or billboard by hand rarely follows the perspective
exactly (V. Conotter, G. Boato and H. Farid, "Detecting photo manipulation
on signs and billboards", ICIP 2010): a second rectangle on the same plane
must come out with right angles after rectification.

Uncertainty: every click is perturbed with a standard deviation of half the
click tolerance (Monte Carlo), as in the other geometry tools.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

SAMPLES = 1000
SD_PER_TOLERANCE = 0.5
TAIL = 0.003 / 4  # per corner, four corners per rectangle
ANGLE_FLOOR = 0.5  # degrees of deviation from 90 that are never flagged (printing, mounting)
MAX_SIDE = 2400  # rectified view size limit, pixels


def _h(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1)


def _signed_area(corners) -> float:
    """Positive when the outline runs clockwise on screen (y down)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    x, y = c[:, 0], c[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_convex(corners) -> bool:
    c = np.asarray(corners, np.float64).reshape(4, 2)
    d = np.roll(c, -1, 0) - c
    cross = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
    return bool(np.all(cross > 0) or np.all(cross < 0))


def homography(src, dst) -> np.ndarray:
    """Exact homography mapping four src points onto four dst points (DLT, float64)."""
    A = []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    Hm = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    return Hm / Hm[2, 2] if abs(Hm[2, 2]) > 1e-12 else Hm


UNIT = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def _aspect(corners: np.ndarray, centre: np.ndarray, focal: float | None):
    """(width / height, focal used) of the rectangle, or (None, None)."""
    Hm = homography(UNIT, corners - centre)
    h1, h2 = Hm[:, 0], Hm[:, 1]
    if focal is None:
        den = h1[2] * h2[2]
        if abs(den) < 1e-15:
            return None, None
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
        if not np.isfinite(f2) or f2 <= 0:
            return None, None
    else:
        f2 = focal * focal
    w = np.array([1.0, 1.0, f2])
    a, b = h1 @ (w * h1), h2 @ (w * h2)
    if a <= 0 or b <= 0:
        return None, None
    return float(np.sqrt(a / b)), float(np.sqrt(f2))


@dataclass
class Plane:
    """Reference rectangle: image corners and real size (height None: estimated)."""

    corners: np.ndarray
    width: float
    height: float | None = None
    tolerance: float = 2.0  # click accuracy, pixels
    focal: float | None = None  # pixels, for the aspect ratio; None: estimated from the rectangle
    image_size: tuple[int, int] = (0, 0)  # (width, height) of the photo

    @property
    def centre(self) -> np.ndarray:
        return np.array([(self.image_size[0] - 1) / 2, (self.image_size[1] - 1) / 2], float)


@dataclass
class Solution:
    H: np.ndarray | None  # plane coordinates (real units) -> image
    width: float
    height: float | None
    height_sd: float | None
    focal: float | None  # focal length used or estimated, pixels
    estimated_height: bool
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.H is not None

    def to_plane(self, pts) -> np.ndarray:
        q = _h(np.asarray(pts, float)) @ np.linalg.inv(self.H).T
        return q[..., :2] / q[..., 2:]

    def to_image(self, pts) -> np.ndarray:
        q = _h(np.asarray(pts, float)) @ self.H.T
        return q[..., :2] / q[..., 2:]


def _solve(corners, width, height, focal, centre):
    """The first two clicked corners span the width. Clicked counter-clockwise,
    the plane's y axis is flipped so that the rectified view is not mirrored."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    if height is None:
        aspect, f = _aspect(c, centre, focal)
        if aspect is None:
            return None, None, None
        height = width / aspect
    else:
        f = focal
    plane = UNIT * [width, height]
    if _signed_area(c) < 0:
        plane[:, 1] = height - plane[:, 1]
    return homography(plane, c), height, f


def solve(plane: Plane) -> Solution:
    c = np.asarray(plane.corners, float).reshape(4, 2)
    if not is_convex(c):
        return Solution(None, plane.width, plane.height, None, None, plane.height is None, ["The four corners do not form a convex outline."])
    Hm, height, f = _solve(c, plane.width, plane.height, plane.focal, plane.centre)
    if Hm is None:
        note = (
            "The aspect ratio cannot be estimated: the rectangle is seen almost straight on or its outline is not a "
            "rectangle in perspective. Enter its height, or a focal length."
        )
        return Solution(None, plane.width, None, None, None, True, [note])
    out = Solution(Hm, plane.width, height, None, f, plane.height is None)
    if plane.height is None:
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(SAMPLES // 4):
            _, hh, _ = _solve(_jitter(c, plane.tolerance, rng), plane.width, None, plane.focal, plane.centre)
            if hh is not None:
                draws.append(hh)
        out.height_sd = _robust_sd(np.asarray(draws)) if len(draws) > 10 else None
        if len(draws) < SAMPLES // 8:
            out.notes.append("The estimated height is very uncertain: most perturbed outlines give no solution.")
    return out


def _jitter(p, tolerance, rng) -> np.ndarray:
    p = np.asarray(p, float)
    return p + rng.normal(0, SD_PER_TOLERANCE * tolerance, p.shape)


def _robust_sd(x: np.ndarray) -> float:
    q1, q3 = np.percentile(x, [25, 75])
    return float((q3 - q1) / 1.349)


def _draws(plane: Plane, extra: np.ndarray, seed: int):
    """Perturbed homographies and perturbed extra points: (list of H, list of points)."""
    rng = np.random.default_rng(seed)
    c = np.asarray(plane.corners, float).reshape(4, 2)
    hs, ps = [], []
    for _ in range(SAMPLES):
        Hm, _, _ = _solve(_jitter(c, plane.tolerance, rng), plane.width, plane.height, plane.focal, plane.centre)
        if Hm is None:
            continue
        hs.append(Hm)
        ps.append(_jitter(extra, plane.tolerance, rng))
    return hs, ps


def _to_plane(Hm, pts):
    q = _h(pts) @ np.linalg.inv(Hm).T
    return q[..., :2] / q[..., 2:]


@dataclass
class Distance:
    value: float
    sd: float


def measure(plane: Plane, a, b, seed: int = 0) -> Distance | None:
    """Real distance between two image points that lie on the plane."""
    sol = solve(plane)
    if not sol.ok:
        return None
    pa, pb = sol.to_plane(np.array([a, b], float))
    value = float(np.linalg.norm(pa - pb))
    hs, ps = _draws(plane, np.array([a, b], float), seed)
    d = [np.linalg.norm(np.subtract(*_to_plane(Hm, p))) for Hm, p in zip(hs, ps)]
    return Distance(value, _robust_sd(np.asarray(d)) if len(d) > 10 else float("nan"))


def _angles(q: np.ndarray) -> np.ndarray:
    """Interior angles (degrees) at the four corners of a quadrilateral."""
    prev, nxt = np.roll(q, 1, 0) - q, np.roll(q, -1, 0) - q
    cos = (prev * nxt).sum(1) / (np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


@dataclass
class RectangleCheck:
    angles: np.ndarray  # rectified corner angles, degrees
    sd: np.ndarray  # their Monte Carlo spread
    flagged: bool  # some angle is surely not a right angle
    worst: float  # largest deviation from 90 degrees

    def summary(self) -> str:
        a = ", ".join(f"{x:.1f}°" for x in self.angles)
        if self.flagged:
            return f"angles {a}: not a rectangle on this plane (perspective differs by up to {self.worst:.1f}°)"
        return f"angles {a}: right angles within the uncertainty (±{float(np.max(self.sd)):.1f}°)"


def check_rectangle(plane: Plane, quad, seed: int = 0) -> RectangleCheck | None:
    """Does a second outline on the same plane come out rectangular?"""
    sol = solve(plane)
    if not sol.ok:
        return None
    q = np.asarray(quad, np.float64).reshape(4, 2)
    angles = _angles(sol.to_plane(q))
    hs, ps = _draws(plane, q, seed)
    draws = np.array([_angles(_to_plane(Hm, p)) for Hm, p in zip(hs, ps)])
    if len(draws) < 10:
        return RectangleCheck(angles, np.full(4, np.nan), False, float(np.abs(angles - 90).max()))
    sd = np.array([_robust_sd(draws[:, k]) for k in range(4)])
    low = ((draws <= 90 + ANGLE_FLOOR).mean(0) < TAIL) & (angles > 90 + ANGLE_FLOOR)
    high = ((draws >= 90 - ANGLE_FLOOR).mean(0) < TAIL) & (angles < 90 - ANGLE_FLOOR)
    return RectangleCheck(angles, sd, bool((low | high).any()), float(np.abs(angles - 90).max()))


@dataclass
class Rectified:
    image: np.ndarray
    scale: float  # output pixels per real unit
    origin: np.ndarray  # real plane coordinates of the output's top left pixel

    def to_output(self, plane_pts) -> np.ndarray:
        return (np.asarray(plane_pts, float) - self.origin) * self.scale


def rectify(image: np.ndarray, sol: Solution, margin: float = 0.25, max_side: int = MAX_SIDE) -> Rectified | None:
    """Fronto-parallel view of the plane: the rectangle plus a margin around it.

    The scale keeps about the resolution the rectangle has in the photo,
    limited to max_side pixels; parts of the plane behind the camera's
    horizon are left black."""
    if not sol.ok:
        return None
    W, Hh = sol.width, sol.height
    corners = sol.to_image(UNIT * [W, Hh])
    x, y = corners[:, 0], corners[:, 1]
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    scale = np.sqrt(max(area, 1.0) / (W * Hh))
    span = np.array([W, Hh]) * (1 + 2 * margin)
    scale = min(scale, max_side / span.max())
    size = np.maximum(np.round(span * scale).astype(int), 1)
    origin = -margin * np.array([W, Hh])
    # output pixel -> plane -> image
    S = np.array([[1 / scale, 0, origin[0]], [0, 1 / scale, origin[1]], [0, 0, 1]])
    M = sol.H @ S
    out = cv.warpPerspective(image, M, (int(size[0]), int(size[1])), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_CONSTANT)
    # points on the far side of the plane's vanishing line map through w < 0: blank them
    ys, xs = np.mgrid[0 : size[1], 0 : size[0]]
    w = M[2, 0] * xs + M[2, 1] * ys + M[2, 2]
    out[w <= 0] = 0
    return Rectified(out, float(scale), origin)


def grid_lines(sol: Solution, divisions: int = 10, extent: float = 0.5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Image segments of a grid on the plane (every 1/divisions of the
    rectangle, extending by extent around it), for overlay on the photo."""
    if not sol.ok:
        return []
    W, Hh = sol.width, sol.height
    out = []
    steps = np.arange(-extent, 1 + extent + 1e-9, 1.0 / divisions)
    for t in steps:
        out.append((np.array([t * W, -extent * Hh]), np.array([t * W, (1 + extent) * Hh])))
        out.append((np.array([-extent * W, t * Hh]), np.array([(1 + extent) * W, t * Hh])))
    segs = []
    for a, b in out:
        pts = np.linspace(a, b, 2)
        q = _h(pts) @ sol.H.T
        if (q[:, 2] <= 0).any():  # crosses the vanishing line: skip rather than draw it wrapped
            continue
        segs.append(tuple(q[:, :2] / q[:, 2:]))
    return segs
