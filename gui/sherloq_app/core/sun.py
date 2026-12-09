"""Sun position from metadata versus the light direction shown by the shadows.

A photo's EXIF can state when and where it was taken. From that the sun's
position follows exactly; the cast shadows in the picture show where the
light actually came from. A mismatch means the metadata is wrong (edited
time or place, wrong clock or time zone) or the shadows were composited.

Expected sun position: the NOAA solar calculator equations, which follow
J. Meeus, Astronomical Algorithms (Willmann-Bell, 1991); accurate to well
under a degree for dates between 1901 and 2099, including the standard
atmospheric refraction correction near the horizon.

Measured light direction: the shadow check (``core.geometry``) gives the
region of the image plane where the light's projection must lie. With the
camera's focal length in pixels (from EXIF ``FocalLengthIn35mmFilm``) and
the principal point at the image centre, each image point ``v`` maps to a 3D
direction ``K^-1 [v, 1]`` (negated when the light is behind the camera).
Elevation needs the scene's up direction: from the vanishing point of
vertical edges when the analyst marked them, otherwise the camera is assumed
level (image up = scene up), which is only right for a level camera.
Azimuth additionally needs the compass direction the camera faced
(``GPSImgDirection``).

No Qt dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

# Solar position (NOAA) --------------------------------------------------------


def julian_day(t: datetime) -> float:
    """Julian day of an aware datetime (converted to UTC)."""
    t = t.astimezone(timezone.utc)
    return t.timestamp() / 86400.0 + 2440587.5


def solar_position(t: datetime, lat: float, lon: float, refraction: bool = True) -> tuple[float, float]:
    """Sun elevation and azimuth in degrees (azimuth clockwise from true north).

    ``t`` must be timezone aware; ``lon`` is east positive.
    """
    if t.tzinfo is None:
        raise ValueError("time must be timezone aware")
    jd = julian_day(t)
    tc = (jd - 2451545.0) / 36525.0  # Julian century
    l0 = (280.46646 + tc * (36000.76983 + tc * 0.0003032)) % 360
    m = 357.52911 + tc * (35999.05029 - 0.0001537 * tc)
    e = 0.016708634 - tc * (0.000042037 + 0.0000001267 * tc)
    mr = math.radians(m)
    c = (
        math.sin(mr) * (1.914602 - tc * (0.004817 + 0.000014 * tc))
        + math.sin(2 * mr) * (0.019993 - 0.000101 * tc)
        + math.sin(3 * mr) * 0.000289
    )
    true_long = l0 + c
    omega = math.radians(125.04 - 1934.136 * tc)
    app_long = true_long - 0.00569 - 0.00478 * math.sin(omega)
    eps0 = 23 + (26 + (21.448 - tc * (46.815 + tc * (0.00059 - tc * 0.001813))) / 60) / 60
    eps = math.radians(eps0 + 0.00256 * math.cos(omega))
    decl = math.asin(math.sin(eps) * math.sin(math.radians(app_long)))
    y = math.tan(eps / 2) ** 2
    l0r = math.radians(l0)
    eq_time = 4 * math.degrees(
        y * math.sin(2 * l0r)
        - 2 * e * math.sin(mr)
        + 4 * e * y * math.sin(mr) * math.cos(2 * l0r)
        - 0.5 * y * y * math.sin(4 * l0r)
        - 1.25 * e * e * math.sin(2 * mr)
    )  # minutes
    utc = t.astimezone(timezone.utc)
    minutes = utc.hour * 60 + utc.minute + utc.second / 60 + utc.microsecond / 6e7
    tst = (minutes + eq_time + 4 * lon) % 1440  # true solar time
    ha = tst / 4 - 180  # hour angle, degrees
    latr, har = math.radians(lat), math.radians(ha)
    cos_zen = math.sin(latr) * math.sin(decl) + math.cos(latr) * math.cos(decl) * math.cos(har)
    zen = math.acos(max(-1.0, min(1.0, cos_zen)))
    elev = 90 - math.degrees(zen)
    denom = math.cos(latr) * math.sin(zen)
    if abs(denom) < 1e-12:
        az = 180.0 if lat > math.degrees(decl) else 0.0
    else:
        cos_az = max(-1.0, min(1.0, (math.sin(latr) * math.cos(zen) - math.sin(decl)) / denom))
        a = math.degrees(math.acos(cos_az))
        az = (a + 180) % 360 if ha > 0 else (540 - a) % 360
    if refraction:
        elev += _refraction(elev)
    return elev, az


def _refraction(elev: float) -> float:
    """NOAA's approximate atmospheric refraction, degrees."""
    if elev > 85:
        return 0.0
    te = math.tan(math.radians(elev))
    if elev > 5:
        r = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
    elif elev > -0.575:
        r = 1735 + elev * (-518.2 + elev * (103.4 + elev * (-12.79 + elev * 0.711)))
    else:
        r = -20.772 / te
    return r / 3600


# Metadata ---------------------------------------------------------------------


@dataclass
class Capture:
    """What the file claims about when, where and how it was taken."""

    local_time: datetime | None = None  # DateTimeOriginal, no time zone
    utc_offset: timedelta | None = None  # OffsetTimeOriginal, if present
    gps_time: datetime | None = None  # GPS date and time stamp, UTC
    lat: float | None = None
    lon: float | None = None
    heading: float | None = None  # direction the camera faced, degrees
    heading_ref: str | None = None  # "T" true north, "M" magnetic
    focal_35mm: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def has_place(self) -> bool:
        return self.lat is not None and self.lon is not None

    def times_utc(self) -> list[tuple[datetime, str]]:
        """Candidate UTC capture times with a label saying where each comes from."""
        if self.gps_time is not None:
            return [(self.gps_time, "GPS time (UTC)")]
        if self.local_time is None:
            return []
        if self.utc_offset is not None:
            tz = timezone(self.utc_offset)
            return [(self.local_time.replace(tzinfo=tz), f"local time, UTC{_fmt_offset(self.utc_offset)}")]
        if self.lon is None:
            return []
        # no zone stored: the solar zone from longitude, and one hour later
        # (daylight saving); real zones can differ more, which the report says
        base = round(self.lon / 15)
        out = []
        for h in (base, base + 1):
            off = timedelta(hours=h)
            out.append((self.local_time.replace(tzinfo=timezone(off)), f"local time, assumed UTC{_fmt_offset(off)}"))
        return out


def _fmt_offset(off: timedelta) -> str:
    minutes = int(off.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    minutes = abs(minutes)
    return f"{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def _rational(v) -> float:
    try:
        return float(v)
    except TypeError:
        return float(v[0]) / float(v[1])


def _dms(values, ref) -> float:
    d, m, s = (_rational(x) for x in values)
    out = d + m / 60 + s / 3600
    return -out if str(ref).strip().upper() in ("S", "W") else out


def read_capture(path: str) -> Capture:
    cap = Capture()
    try:
        from PIL import Image

        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
            gps = exif.get_ifd(0x8825)
    except Exception as e:  # noqa: BLE001
        cap.notes.append(f"Could not read metadata: {e}")
        return cap
    raw = sub.get(0x9003) or exif.get(0x0132)  # DateTimeOriginal, else DateTime
    if raw:
        try:
            cap.local_time = datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            cap.notes.append(f"Unreadable date {raw!r}")
    off = sub.get(0x9011) or sub.get(0x9010)  # OffsetTimeOriginal, OffsetTime
    if off:
        try:
            text = str(off).strip("\x00 ")
            sign = -1 if text.startswith("-") else 1
            hh, mm = text.lstrip("+-").split(":")
            cap.utc_offset = sign * timedelta(hours=int(hh), minutes=int(mm))
        except ValueError:
            cap.notes.append(f"Unreadable time zone {off!r}")
    if 0xA405 in sub:
        cap.focal_35mm = _rational(sub[0xA405]) or None
    try:
        if 2 in gps and 4 in gps:
            cap.lat = _dms(gps[2], gps.get(1, "N"))
            cap.lon = _dms(gps[4], gps.get(3, "E"))
            if not (math.isfinite(cap.lat) and math.isfinite(cap.lon)) or (cap.lat == 0 and cap.lon == 0):
                cap.notes.append("GPS position empty (zero or undefined values)")
                cap.lat = cap.lon = None
        if 29 in gps and 7 in gps:
            date = datetime.strptime(str(gps[29]).strip("\x00 "), "%Y:%m:%d")
            h, m, s = (_rational(x) for x in gps[7])
            cap.gps_time = date.replace(tzinfo=timezone.utc) + timedelta(hours=h, minutes=m, seconds=s)
        if 17 in gps:
            cap.heading = _rational(gps[17]) % 360
            cap.heading_ref = str(gps.get(16, "T")).strip("\x00 ").upper() or "T"
    except (ValueError, TypeError, ZeroDivisionError) as e:
        cap.notes.append(f"Unreadable GPS data: {e}")
    return cap


# Light direction from the image --------------------------------------------


def intrinsics(width: int, height: int, focal_px: float) -> np.ndarray:
    return np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1]], float)


def focal_from_35mm(focal_35mm: float, width: int, height: int) -> float:
    """Focal length in pixels from the 35 mm equivalent (36 mm frame width)."""
    return focal_35mm * max(width, height) / 36.0


def up_direction(K: np.ndarray, vertical_vp: np.ndarray | None) -> np.ndarray:
    """Scene up in camera coordinates (x right, y down, z forward)."""
    if vertical_vp is None:
        return np.array([0.0, -1.0, 0.0])
    u = np.linalg.solve(K, np.asarray(vertical_vp, float))
    u /= np.linalg.norm(u)
    return -u if u[1] > 0 else u  # up points towards the top of the image


def light_direction(K: np.ndarray, point: np.ndarray, behind: bool) -> np.ndarray:
    """Unit direction towards the light for its projection ``point`` (homogeneous or 2D)."""
    p = np.asarray(point, float)
    if p.shape == (2,):
        p = np.array([p[0], p[1], 1.0])
    d = np.linalg.solve(K, p)
    d /= np.linalg.norm(d)
    return -d if behind else d


def elevation_of(d: np.ndarray, up: np.ndarray) -> float:
    return float(np.degrees(np.arcsin(np.clip(d @ up, -1, 1))))


def relative_azimuth(d: np.ndarray, up: np.ndarray) -> float:
    """Clockwise angle (seen from above) from the camera's viewing direction to the light."""
    a = d - (d @ up) * up
    c = np.array([0.0, 0.0, 1.0])
    c = c - (c @ up) * up
    return float(np.degrees(np.arctan2(np.cross(c, a) @ (-up), c @ a)))


def _sample_polygon(poly: np.ndarray, per_edge: int = 200) -> np.ndarray:
    pts = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        t = np.linspace(0, 1, per_edge, endpoint=False)[:, None]
        pts.append(a + t * (b - a))
    return np.vstack(pts)


def _inside_convex(poly: np.ndarray, p: np.ndarray) -> bool:
    n = len(poly)
    signs = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        signs.append(np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])))
    signs = [s for s in signs if s != 0]
    return all(s == signs[0] for s in signs) if signs else False


@dataclass
class LightRange:
    elevation: tuple[float, float]  # degrees, min and max over the feasible region
    azimuth: tuple[float, float] | None  # relative to the camera, degrees clockwise
    behind: bool


def light_range(poly: np.ndarray, behind: bool, K: np.ndarray, up: np.ndarray) -> LightRange:
    """Elevation (and relative azimuth) interval over a feasible light region.

    Directions of a convex image region form a convex spherical polygon, so
    elevation is extreme on its boundary unless the zenith or nadir lies
    inside; both cases are checked.
    """
    poly = np.asarray(poly, float)
    pts = _sample_polygon(poly)
    dirs = [light_direction(K, p, behind) for p in pts]
    elev = [elevation_of(d, up) for d in dirs]
    lo, hi = min(elev), max(elev)
    # zenith / nadir: their projections
    for target in (up, -up):
        proj = K @ (target if not behind else -target)
        if abs(proj[2]) > 1e-12 and proj[2] > 0:
            p2 = proj[:2] / proj[2]
            if _inside_convex(poly, p2):
                e = elevation_of(target, up)
                lo, hi = min(lo, e), max(hi, e)
    az = [relative_azimuth(d, up) for d in dirs]
    az_range = _circular_range(np.array(az))
    return LightRange((lo, hi), az_range, behind)


def _circular_range(angles: np.ndarray) -> tuple[float, float] | None:
    """Smallest arc (start, end) in degrees covering all angles, start may exceed end."""
    a = np.sort(np.mod(angles, 360))
    if len(a) == 0:
        return None
    gaps = np.diff(np.concatenate([a, [a[0] + 360]]))
    k = int(np.argmax(gaps))
    start = a[(k + 1) % len(a)]
    end = a[k]
    if gaps[k] < 1e-9:
        return None
    return float(start), float(end)


def arc_contains(arc: tuple[float, float], angle: float, slack: float = 0.0) -> bool:
    start, end = arc[0] - slack, arc[1] + slack
    width = (end - start) % 360
    return (angle - start) % 360 <= width


# Verdict --------------------------------------------------------------------------


@dataclass
class SunCheck:
    expected: list[tuple[str, float, float]]  # label, elevation, azimuth (true north)
    measured: list[LightRange]
    consistent: bool | None  # None when it cannot be decided
    lines: list[str]


def check(capture: Capture, measured: list[LightRange], heading: float | None = None, tolerance: float = 5.0) -> SunCheck:
    lines: list[str] = []
    expected = []
    if not capture.has_place:
        lines.append("No GPS position in the metadata: the expected sun position is unknown.")
    times = capture.times_utc()
    if capture.has_place and not times:
        lines.append("No capture time in the metadata.")
    if capture.has_place:
        for t, label in times:
            el, az = solar_position(t, capture.lat, capture.lon)
            expected.append((label, el, az))
    if not expected:
        return SunCheck(expected, measured, None, lines)
    for label, el, az in expected:
        lines.append(f"Expected sun ({label}): {el:.1f}° above the horizon, azimuth {az:.0f}° from north.")
        if el < 0:
            lines.append("At that time the sun was below the horizon: sunlit shadows are impossible.")
    if capture.utc_offset is None and capture.gps_time is None:
        lines.append("The file stores no time zone; the zone was guessed from the longitude.")
    if not measured:
        lines.append("Mark consistent cast shadows to measure the light direction.")
        return SunCheck(expected, measured, None, lines)
    ok_any = False
    for rng in measured:
        side = "behind" if rng.behind else "in front of"
        lines.append(
            f"Shadows (light {side} the camera): sun elevation between {rng.elevation[0]:.1f}° and {rng.elevation[1]:.1f}°."
        )
        for _, el, az in expected:
            ok = rng.elevation[0] - tolerance <= el <= rng.elevation[1] + tolerance
            if ok and heading is not None and rng.azimuth is not None:
                rel = (az - heading) % 360
                ok = arc_contains(rng.azimuth, rel, tolerance)
                lines.append(
                    f"Expected azimuth relative to the camera heading: {rel:.0f}°; shadows allow "
                    f"{rng.azimuth[0]:.0f}° to {rng.azimuth[1]:.0f}°."
                )
            ok_any |= ok
    return SunCheck(expected, measured, ok_any, lines)
