"""Camera focal length and optical centre from vanishing points.

Lines that are parallel in the scene meet at a vanishing point. For three
mutually orthogonal scene directions (the edges of a building or a room: two
horizontal directions and the vertical) the three vanishing points v1, v2, v3
fix the camera's intrinsics. With square pixels and no skew, the image of the
absolute conic is

    w = [[1, 0, -px], [0, 1, -py], [-px, -py, px^2 + py^2 + f^2]]

and every pair of orthogonal directions gives one linear equation
vi^T w vj = 0 in its three unknowns. Three pairs give the principal point
(px, py) and the focal length f in pixels; the principal point is then the
orthocentre of the triangle of vanishing points (B. Caprile and V. Torre,
"Using vanishing points for camera calibration", IJCV 4(2), 1990). With two
directions only, the principal point is assumed at the image centre and only
f follows.

Forensic use:

* The principal point of an uncropped photo lies close to the image centre.
  Far off the centre means the photo was cropped off centre, or the lines
  were drawn on parts that come from different photos (M. K. Johnson and
  H. Farid, "Detecting photographic composites of people", IWDW 2007,
  estimate it per person for that reason).
* EXIF FocalLengthIn35mmFilm predicts f in pixels: f35 * diagonal / 43.27 mm.
  A larger f than that is what a crop (or digital zoom) gives, by the crop
  factor; a smaller f is impossible for an unaltered frame from that camera:
  a composite, metadata from another camera, or wrongly chosen lines.

Uncertainty: segments that miss their direction's vanishing point by more
than their tolerance are left out; every remaining endpoint is perturbed with
a standard deviation of half its tolerance (Monte Carlo), and every number is
reported with its spread. Lens distortion bends
long lines near the frame border; trace straight edges near the centre where
possible.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from gui.sherloq_app.core.geometry import Segment, VanishingResult, check_vanishing, fit_vanishing_point

DIAG_35 = float(np.hypot(36.0, 24.0))  # 35 mm film frame diagonal, mm
SAMPLES = 1000
SD_PER_TOLERANCE = 0.5  # a segment tolerance is the largest plausible endpoint error, taken as two standard deviations
TAIL = 0.003  # a deviation counts when fewer than this share of Monte Carlo draws reach it (3 sd for a Gaussian)
CENTRE_FLOOR = 0.03  # principal point offsets below this fraction of the diagonal are normal (lens tolerances)
RATIO_FLOOR = 0.06  # focal ratios within this of 1 are normal (EXIF rounding, focus breathing)


@dataclass
class Direction:
    """Segments drawn along one scene direction."""

    segments: list[Segment] = field(default_factory=list)
    name: str = ""


@dataclass
class Intrinsics:
    vanishing: list[np.ndarray]  # homogeneous, one per usable direction
    checks: list[VanishingResult]  # per direction: flagged segments do not share its point and are left out
    free_centre: bool  # principal point estimated (three directions) or assumed at the image centre
    focal: float | None  # pixels
    focal_sd: float | None
    principal: np.ndarray | None  # pixels
    principal_cov: np.ndarray | None
    centre: np.ndarray
    diagonal: float
    pair_focals: list[tuple[str, float | None]] = field(default_factory=list)  # per pair, centre assumed
    expected: float | None = None  # from EXIF, pixels
    ratio: float | None = None  # focal / expected
    ratio_sd: float | None = None
    invalid_share: float = 0.0  # Monte Carlo draws without a real solution
    centre_tail: float | None = None  # share of draws at least as far from the estimate as the image centre
    shorter_tail: float | None = None  # share of draws with a focal ratio at least 1 - RATIO_FLOOR
    longer_tail: float | None = None  # share of draws with a focal ratio at most 1 + RATIO_FLOOR
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.focal is not None

    @property
    def centre_offset(self) -> float | None:
        """Principal point distance from the image centre, fraction of the diagonal."""
        if self.principal is None or not self.free_centre:
            return None
        return float(np.linalg.norm(self.principal - self.centre) / self.diagonal)

    @property
    def centre_sigmas(self) -> float | None:
        """Mahalanobis distance of the image centre from the estimated principal point."""
        if self.principal is None or self.principal_cov is None or not self.free_centre:
            return None
        d = self.principal - self.centre
        try:
            return float(np.sqrt(d @ np.linalg.solve(self.principal_cov, d)))
        except np.linalg.LinAlgError:
            return None

    @property
    def off_centre(self) -> bool:
        t, o = self.centre_tail, self.centre_offset
        return t is not None and o is not None and t < TAIL and o > CENTRE_FLOOR

    @property
    def focal_verdict(self) -> str:
        """'', 'consistent', 'longer' (crop or digital zoom) or 'shorter' (impossible)."""
        if self.ratio is None or self.shorter_tail is None or self.longer_tail is None:
            return ""
        if self.longer_tail < TAIL:
            return "longer"
        if self.shorter_tail < TAIL:
            return "shorter"
        return "consistent"

    @property
    def field_of_view(self) -> float | None:
        """Horizontal field of view, degrees."""
        if self.focal is None:
            return None
        return float(np.degrees(2 * np.arctan(self.centre[0] / self.focal)))

    def summary(self) -> str:
        if not self.ok:
            return " ".join(self.notes) or "Not enough lines."
        parts = [f"Focal length {self.focal:.0f} ± {self.focal_sd:.0f} px (horizontal view {self.field_of_view:.0f}°)."]
        if self.free_centre and self.principal is not None:
            parts.append(
                f"Optical centre at ({self.principal[0]:.0f}, {self.principal[1]:.0f}), {100 * self.centre_offset:.1f}% of the diagonal "
                f"from the image centre ({self.centre_sigmas:.1f} sd)."
            )
            if self.off_centre:
                parts.append("That is far off centre: the photo was cropped off centre, or the lines come from parts of different photos.")
        else:
            parts.append("Optical centre assumed at the image centre (draw a third direction to estimate it).")
        if self.expected is not None:
            parts.append(f"EXIF predicts {self.expected:.0f} px; ratio {self.ratio:.2f} ± {self.ratio_sd:.2f}.")
            v = self.focal_verdict
            if v == "longer":
                parts.append(f"Longer than the lens: consistent with a crop to about 1/{self.ratio:.2f} of the frame or digital zoom.")
            elif v == "shorter":
                parts.append("Shorter than the lens allows: the scene does not fit this camera (composite, foreign metadata or wrong lines).")
            else:
                parts.append("Consistent with the EXIF focal length.")
        bad = sum(len(c.flagged) for c in self.checks)
        if bad:
            parts.append(f"{bad} segment(s) miss their vanishing point.")
        parts.extend(self.notes)
        return " ".join(parts)


def expected_focal(f35: float | None, width: int, height: int) -> float | None:
    """Focal length in pixels that a 35 mm equivalent focal length predicts."""
    if not f35 or f35 <= 0:
        return None
    return float(f35 * np.hypot(width, height) / DIAG_35)


def read_f35(path: str) -> float | None:
    """EXIF FocalLengthIn35mmFilm, or None."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            sub = im.getexif().get_ifd(0x8769)
            value = sub.get(0xA405)
        return float(value) if value else None
    except Exception:  # noqa: BLE001
        return None


def _solve(vps: list[np.ndarray], centre: np.ndarray, scale: float, free: bool):
    """Principal point and focal length (pixels) from homogeneous vanishing
    points of orthogonal directions; (None, None) when there is no real solution."""
    v = []
    for p in vps:
        q = np.array([p[0] - centre[0] * p[2], p[1] - centre[1] * p[2], p[2] * scale], float)
        v.append(q / np.linalg.norm(q))
    rows, rhs = [], []
    for a, b in combinations(v, 2):
        rows.append([a[0] * b[2] + a[2] * b[0], a[1] * b[2] + a[2] * b[1], a[2] * b[2]])
        rhs.append(-(a[0] * b[0] + a[1] * b[1]))
    A, y = np.asarray(rows), np.asarray(rhs)
    if free:
        if len(rows) < 3 or np.linalg.cond(A) > 1e8:
            return None, None
        a, b, c = np.linalg.solve(A, y)
    else:
        col = A[:, 2]
        if np.abs(col).max() < 1e-9:
            return None, None
        a = b = 0.0
        c = float(col @ y / (col @ col))
    f2 = c - a * a - b * b
    if not np.isfinite(f2) or f2 <= 0:
        return None, None
    return centre + scale * np.array([-a, -b]), float(scale * np.sqrt(f2))


def _batch_vanishing(direction: Direction, rng, n: int) -> np.ndarray:
    """n vanishing points (n, 3) of the direction's segments, endpoints
    perturbed; the same normalized least squares as fit_vanishing_point."""
    a = np.array([s.a for s in direction.segments], float)
    b = np.array([s.b for s in direction.segments], float)
    sd = SD_PER_TOLERANCE * np.array([s.tolerance for s in direction.segments], float)[None, :, None]
    pts = np.concatenate([a, b])
    centre = pts.mean(0)
    scale = max(np.abs(pts - centre).max(), 1.0)
    a = (a[None] + rng.normal(0, 1, (n,) + a.shape) * sd - centre) / scale
    b = (b[None] + rng.normal(0, 1, (n,) + b.shape) * sd - centre) / scale
    ones = np.ones(a.shape[:2] + (1,))
    lines = np.cross(np.concatenate([a, ones], -1), np.concatenate([b, ones], -1))
    lines /= np.maximum(np.linalg.norm(lines[..., :2], axis=-1, keepdims=True), 1e-12)
    v = np.linalg.svd(lines)[2][:, -1]
    return np.stack([scale * v[:, 0] + centre[0] * v[:, 2], scale * v[:, 1] + centre[1] * v[:, 2], v[:, 2]], 1)


def estimate(directions: list[Direction], width: int, height: int, f35: float | None = None, seed: int = 0) -> Intrinsics:
    """Intrinsics from two or three orthogonal directions, each with two or more segments."""
    centre = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    diagonal = float(np.hypot(width, height))
    scale = diagonal / 2
    usable = [d for d in directions if len(d.segments) >= 2]
    checks = [check_vanishing(d.segments) for d in usable]
    usable = [
        Direction([s for k, s in enumerate(d.segments) if k not in c.flagged], d.name) if len(d.segments) - len(c.flagged) >= 2 else d
        for d, c in zip(usable, checks)
    ]
    vps = [fit_vanishing_point(d.segments) for d in usable]
    out = Intrinsics(vps, checks, len(usable) >= 3, None, None, None, None, centre, diagonal)
    out.expected = expected_focal(f35, width, height)
    if len(usable) < 2:
        out.notes.append("Draw two or more segments along each of at least two orthogonal directions.")
        return out
    usable, vps = usable[:3], vps[:3]
    for (i, a), (j, b) in combinations(enumerate(vps), 2):
        _, fij = _solve([a, b], centre, scale, False)
        out.pair_focals.append((f"{usable[i].name or i + 1} × {usable[j].name or j + 1}", fij))
    free = len(usable) == 3
    p0, f0 = _solve(vps, centre, scale, free)
    if f0 is None and free:
        free = False
        p0, f0 = _solve(vps, centre, scale, False)
        out.notes.append("The three vanishing points do not fix the optical centre (two are nearly at infinity); assumed at the image centre.")
    out.free_centre = free
    if f0 is None:
        out.notes.append("No real focal length: the directions are not orthogonal, or a vanishing point lies on the wrong side.")
        return out
    rng = np.random.default_rng(seed)
    draws = [_batch_vanishing(d, rng, SAMPLES) for d in usable]
    fs, ps = [], []
    for k in range(SAMPLES):
        p, f = _solve([v[k] for v in draws], centre, scale, free)
        if f is not None:
            fs.append(f)
            ps.append(p)
    out.invalid_share = 1 - len(fs) / SAMPLES
    if len(fs) < SAMPLES // 4:
        out.notes.append("Too uncertain: most perturbed draws have no real solution.")
        return out
    fs, ps = np.asarray(fs), np.asarray(ps)
    out.focal, out.focal_sd = f0, float(_robust_sd(fs))
    out.principal = p0
    out.principal_cov = _robust_cov(ps) if free else None
    if out.invalid_share > 0.1:
        out.notes.append(f"{100 * out.invalid_share:.0f}% of perturbed draws had no solution; the spread is underestimated.")
    if free:
        cov = out.principal_cov
        m = lambda d: np.einsum("...i,...i->...", d, np.linalg.solve(cov, d.T).T)  # noqa: E731
        out.centre_tail = float((m(ps - p0) >= m((centre - p0)[None])[0]).mean())
    if out.expected is not None:
        r = fs / out.expected
        out.ratio, out.ratio_sd = f0 / out.expected, float(_robust_sd(r))
        # draws without a solution count as compatible with anything
        keep = 1 - out.invalid_share
        out.shorter_tail = float((r >= 1 - RATIO_FLOOR).mean() * keep + out.invalid_share)
        out.longer_tail = float((r <= 1 + RATIO_FLOOR).mean() * keep + out.invalid_share)
    return out


def _robust_sd(x: np.ndarray) -> float:
    q1, q3 = np.percentile(x, [25, 75])
    return float((q3 - q1) / 1.349)


def _robust_cov(p: np.ndarray) -> np.ndarray:
    """Covariance of the central 90% of draws (by distance from the median), rescaled."""
    med = np.median(p, 0)
    d = np.linalg.norm(p - med, axis=1)
    keep = p[d <= np.percentile(d, 90)]
    cov = np.cov(keep.T)
    # trimming 10% of a 2D Gaussian by radius shrinks the variance by about 1 / 0.744
    return cov / 0.744 + np.eye(2) * 1e-6
