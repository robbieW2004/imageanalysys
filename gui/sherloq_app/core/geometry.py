"""Physical consistency checks on user drawn constraints.

Cast shadows
------------
A point light (or the sun), an object point and the shadow it casts are
collinear in 3D, and stay collinear after projection. If the light is in
front of the camera, its projection L lies on the ray that starts at the
shadow point S and passes through the object point O. If the light is behind
the camera, the projection flips and L lies on the opposite ray. Allowing for
placement error, each shadow gives a wedge with apex S. All wedges of one
image must share a common point (for the same case, front or behind);
otherwise no single light source explains the shadows. This is the cast
shadow test of E. Kee, J. O'Brien, H. Farid, "Exposing photo manipulation
from shading and shadows", ACM Transactions on Graphics, 2014.

Feasibility is computed exactly by intersecting the half planes of all wedges
(convex polygon clipping) inside a large box around the image; a light whose
projection lies farther than the box (light nearly parallel to the image
plane) is approximated by the box edge.

Reflections
-----------
Lines from reflected points to the object points they show meet at the
vanishing point of the mirror's normal; the same wedge test applies with that
point in place of the light (O'Brien and Farid, ACM TOG 2012).

Vanishing points
----------------
Lines that are parallel in the scene meet at one vanishing point in the
image. For a set of drawn segments the largest subset that agrees on one
point is found (every pairwise intersection is tried), the point is refitted
on that subset by least squares, and every segment is tested against the
point fitted from the subset without itself (leave one out): a segment is
flagged when no line through that point passes within the tolerance of both
of its endpoints.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

BOX_FACTOR = 50  # feasible region search box: image size times this, on each side

Point = tuple[float, float]


# Basic geometry -------------------------------------------------------------


def _rot(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


@dataclass
class HalfPlane:
    """Points p with a . p <= b."""

    a: np.ndarray
    b: float

    def contains(self, p, eps: float = 1e-9) -> bool:
        return float(self.a @ np.asarray(p, float)) <= self.b + eps * (1 + abs(self.b))


def clip(polygon: np.ndarray, hp: HalfPlane) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex polygon by one half plane."""
    if len(polygon) == 0:
        return polygon
    out = []
    n = len(polygon)
    vals = polygon @ hp.a - hp.b
    for i in range(n):
        p, q = polygon[i], polygon[(i + 1) % n]
        vp, vq = vals[i], vals[(i + 1) % n]
        if vp <= 0:
            out.append(p)
        if (vp < 0 < vq) or (vq < 0 < vp):
            t = vp / (vp - vq)
            out.append(p + t * (q - p))
    return np.array(out) if out else np.zeros((0, 2))


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def search_box(width: float, height: float, factor: float = BOX_FACTOR) -> np.ndarray:
    return np.array(
        [
            [-factor * width, -factor * height],
            [(factor + 1) * width, -factor * height],
            [(factor + 1) * width, (factor + 1) * height],
            [-factor * width, (factor + 1) * height],
        ],
        float,
    )


# Cast shadows ---------------------------------------------------------------


@dataclass
class ShadowConstraint:
    """Shadow point S and the object point O that casts it, in image pixels."""

    shadow: Point
    obj: Point
    tolerance: float = 5.0  # uncertainty of the object point, pixels

    @property
    def half_angle(self) -> float:
        """Wedge half angle (radians) from the tolerance at the object point."""
        dist = float(np.hypot(self.obj[0] - self.shadow[0], self.obj[1] - self.shadow[1]))
        if dist == 0:
            return np.pi / 2
        return float(min(np.arctan2(self.tolerance, dist), np.radians(89)))

    def direction(self, behind: bool = False) -> np.ndarray:
        d = np.asarray(self.obj, float) - np.asarray(self.shadow, float)
        d /= max(np.linalg.norm(d), 1e-12)
        return -d if behind else d

    def wedge(self, behind: bool = False) -> list[HalfPlane]:
        """Two half planes whose intersection is the wedge with apex S."""
        s = np.asarray(self.shadow, float)
        d = self.direction(behind)
        u1, u2 = _rot(d, -self.half_angle), _rot(d, self.half_angle)
        a1 = np.array([u1[1], -u1[0]])  # cross(u1, p - s) >= 0
        a2 = np.array([-u2[1], u2[0]])  # cross(p - s, u2) >= 0
        return [HalfPlane(a1, float(a1 @ s)), HalfPlane(a2, float(a2 @ s))]

    def boundary_rays(self, behind: bool = False) -> tuple[np.ndarray, np.ndarray]:
        d = self.direction(behind)
        return _rot(d, -self.half_angle), _rot(d, self.half_angle)


def feasible_region(constraints: list[ShadowConstraint], box: np.ndarray, behind: bool) -> np.ndarray:
    """Polygon of possible projected light positions (empty if inconsistent)."""
    poly = box.copy()
    for c in constraints:
        for hp in c.wedge(behind):
            poly = clip(poly, hp)
            if len(poly) == 0:
                return poly
    return poly if polygon_area(poly) > 1e-6 else np.zeros((0, 2))


@dataclass
class ShadowResult:
    consistent: bool
    front: np.ndarray  # feasible polygon, light in front of the camera
    behind: np.ndarray  # feasible polygon, light behind the camera
    suspects: list[int] = field(default_factory=list)  # removing one of these restores consistency
    conflicts: list[tuple[int, int]] = field(default_factory=list)  # pairs that alone are inconsistent


def check_shadows(constraints: list[ShadowConstraint], width: float, height: float) -> ShadowResult:
    """Test whether one light source can explain every cast shadow."""
    box = search_box(width, height)

    def regions(cs):
        return feasible_region(cs, box, False), feasible_region(cs, box, True)

    front, behind = regions(constraints)
    ok = len(front) > 0 or len(behind) > 0
    result = ShadowResult(ok, front, behind)
    if ok or len(constraints) < 2:
        return result
    for i in range(len(constraints)):
        rest = constraints[:i] + constraints[i + 1 :]
        f, b = regions(rest)
        if len(f) or len(b):
            result.suspects.append(i)
    for i, j in combinations(range(len(constraints)), 2):
        f, b = regions([constraints[i], constraints[j]])
        if not len(f) and not len(b):
            result.conflicts.append((i, j))
    return result


def check_reflections(constraints: list[ShadowConstraint], width: float, height: float) -> ShadowResult:
    """Test whether one planar mirror (or water surface) explains every reflection.

    Each constraint holds a reflected point (in ``shadow``) and the object
    point it shows (in ``obj``). In 3D, the segments joining points to their
    mirror images are all parallel to the mirror's normal, so in the image
    their lines meet at the normal's vanishing point, on the ray from the
    reflection through the object (normal facing away from the camera) or on
    the opposite ray (facing the camera) for all of them alike: exactly the
    wedge test of cast shadows with the light replaced by that vanishing point
    (J. F. O'Brien and H. Farid, "Exposing photo manipulation with inconsistent
    reflections", ACM Transactions on Graphics 31(1), 2012).
    """
    return check_shadows(constraints, width, height)


# Vanishing points -----------------------------------------------------------


@dataclass
class Segment:
    a: Point
    b: Point
    tolerance: float = 2.0  # endpoint uncertainty, pixels

    @property
    def length(self) -> float:
        return float(np.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1]))


def _normalizer(segments: list[Segment]):
    pts = np.array([p for s in segments for p in (s.a, s.b)], float)
    center = pts.mean(axis=0)
    scale = max(np.abs(pts - center).max(), 1.0)
    return center, scale


def fit_vanishing_point(segments: list[Segment]) -> np.ndarray:
    """Homogeneous vanishing point (x, y, w) in pixel coordinates.

    Least squares on normalized homogeneous lines (the smallest right singular
    vector). w close to 0 means the lines are parallel in the image.
    """
    center, scale = _normalizer(segments)
    lines = []
    for s in segments:
        a = np.r_[(np.asarray(s.a, float) - center) / scale, 1.0]
        b = np.r_[(np.asarray(s.b, float) - center) / scale, 1.0]
        line = np.cross(a, b)
        lines.append(line / max(np.linalg.norm(line[:2]), 1e-12))
    _, _, vt = np.linalg.svd(np.array(lines))
    v = vt[-1]
    # back to pixel coordinates: x_pix = scale * x_n + center * w
    vp = np.array([scale * v[0] + center[0] * v[2], scale * v[1] + center[1] * v[2], v[2]])
    return vp / np.linalg.norm(vp)


def segment_deviation(seg: Segment, vp: np.ndarray) -> tuple[float, float]:
    """(angle in degrees, worst endpoint distance in pixels) from the best line through vp.

    The line through vp and the segment midpoint is used, which is the best
    line through vp for a segment up to second order.
    """
    a, b = np.asarray(seg.a, float), np.asarray(seg.b, float)
    m = (a + b) / 2
    if abs(vp[2]) > 1e-12 and np.all(np.isfinite(vp[:2] / vp[2])):
        direction = vp[:2] / vp[2] - m
    else:
        direction = vp[:2]
    norm = np.linalg.norm(direction)
    if norm < 1e-9:  # vanishing point on the segment midpoint
        return 0.0, 0.0
    direction /= norm
    seg_dir = (b - a) / max(np.linalg.norm(b - a), 1e-12)
    cosang = abs(float(direction @ seg_dir))
    angle = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    normal = np.array([-direction[1], direction[0]])
    dist = max(abs(float((a - m) @ normal)), abs(float((b - m) @ normal)))
    return angle, dist


@dataclass
class VanishingResult:
    vanishing_point: np.ndarray | None  # homogeneous, fitted on all segments
    deviations: list[tuple[float, float]]  # leave one out (degrees, pixels) per segment
    flagged: list[int]
    enough: bool  # at least 3 segments; two lines always meet


def _largest_consistent_set(segments: list[Segment]) -> list[int]:
    """Indices of the largest set of segments that share one vanishing point.

    Every pairwise intersection is a candidate; ties are broken by the total
    endpoint distance. Exhaustive over pairs, which is fine for the tens of
    segments a person draws.
    """
    best, best_key = [], None
    for i, j in combinations(range(len(segments)), 2):
        vp = fit_vanishing_point([segments[i], segments[j]])
        dists = [segment_deviation(s, vp)[1] for s in segments]
        inliers = [k for k, d in enumerate(dists) if d <= segments[k].tolerance]
        key = (len(inliers), -sum(dists[k] for k in inliers))
        if best_key is None or key > best_key:
            best, best_key = inliers, key
    return best


def check_vanishing(segments: list[Segment]) -> VanishingResult:
    """Robust consistency test for segments that should share a vanishing point.

    The largest mutually consistent set is found first, so one wrong segment
    cannot drag the fit and implicate the others. Each segment is then tested
    against the point fitted from the consistent set without itself.
    """
    if len(segments) < 3:
        vp = fit_vanishing_point(segments) if len(segments) == 2 else None
        return VanishingResult(vp, [(0.0, 0.0)] * len(segments), [], False)
    inliers = _largest_consistent_set(segments)
    if len(inliers) < 2:
        inliers = list(range(len(segments)))
    vp = fit_vanishing_point([segments[k] for k in inliers])
    devs, flagged = [], []
    for i, s in enumerate(segments):
        others = [segments[k] for k in inliers if k != i]
        ref = fit_vanishing_point(others) if len(others) >= 2 else vp
        angle, dist = segment_deviation(s, ref)
        devs.append((angle, dist))
        if dist > s.tolerance:
            flagged.append(i)
    return VanishingResult(vp, devs, flagged, True)
