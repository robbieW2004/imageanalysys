"""Scene light from the exposure settings against the sun at the claimed time.

A camera that meters a scene picks aperture N, exposure time t and ISO S so
that the exposure value at ISO 100

    EV100 = log2(N^2 / t) - log2(S / 100)

matches the scene's light level, shifted by any exposure compensation
(scene EV = EV100 + bias). Typical values (the exposure value table of the
photographic literature, e.g. Wikipedia's "Exposure value" article, which
warns they are rough): full sun 15 (snow and sand 16), heavy overcast 12,
bright street scenes at night 8, night street scenes 7 to 8, floodlit
buildings 3 to 5. Where the camera also stores the APEX brightness value
Bv, EV100 = Bv + 5 is used as a second reading.

With the place (GPS) and time of capture, the sun's elevation follows
(``core.sun``). The two must fit:

* sun more than 6 degrees below the horizon (after civil twilight): no
  outdoor scene and hardly any lit interior reaches EV 11;
* sun below the horizon but in twilight: no direct sunlight, so nothing near
  full sun (EV 14 or more).

A bright exposure at night means the time, the date, the place or the time
zone was edited (or the camera clock was wrong). The flash, an artificially
lit stage or a screen can make dark scenes bright only up to EV 10 or so; a
fired flash is noted and the bright night rule still applies. A dark
exposure in daytime proves nothing (indoors).

No Qt dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from gui.sherloq_app.core import sun

NIGHT_ELEV = -6.0  # end of civil twilight
NIGHT_EV = 11.0  # brighter than any night scene in the exposure tables
TWILIGHT_EV = 14.0  # sunlit: needs the sun above the horizon


@dataclass
class Exposure:
    f_number: float | None = None
    exposure_time: float | None = None  # seconds
    iso: float | None = None
    bias: float = 0.0  # exposure compensation, EV
    brightness: float | None = None  # APEX Bv
    flash: bool = False

    @property
    def ev100(self) -> float | None:
        """Scene EV at ISO 100 from the settings, compensation included."""
        if not self.f_number or not self.exposure_time or not self.iso or self.exposure_time <= 0:
            return None
        return math.log2(self.f_number**2 / self.exposure_time) - math.log2(self.iso / 100.0) + self.bias

    @property
    def ev_brightness(self) -> float | None:
        return None if self.brightness is None else self.brightness + 5.0


@dataclass
class DaylightCheck:
    exposure: Exposure
    ev: float | None = None
    times: list[tuple[str, float]] = field(default_factory=list)  # (time label, sun elevation)
    status: str = "not checked"  # "consistent", "inconsistent", "not checked"
    detail: str = ""


def _num(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        try:
            return float(v[0]) / float(v[1])
        except (TypeError, ValueError, ZeroDivisionError, IndexError):
            return None


def read_exposure(path: str) -> Exposure | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            sub = im.getexif().get_ifd(0x8769)
    except Exception:  # noqa: BLE001
        return None
    iso = sub.get(0x8827)  # PhotographicSensitivity (ISOSpeedRatings)
    if isinstance(iso, (tuple, list)):
        iso = iso[0] if iso else None
    exp = Exposure(_num(sub.get(0x829D)), _num(sub.get(0x829A)), _num(iso), _num(sub.get(0x9204)) or 0.0, _num(sub.get(0x9203)))
    fl = sub.get(0x9209)
    try:
        exp.flash = bool(int(fl) & 1) if fl is not None else False
    except (TypeError, ValueError):
        pass
    if exp.ev100 is None and exp.brightness is None:
        return None
    return exp


def judge(ev: float, elev: float) -> str:
    if elev < NIGHT_ELEV and ev >= NIGHT_EV:
        return "inconsistent"
    if elev < 0 and ev >= TWILIGHT_EV:
        return "inconsistent"
    return "consistent"


def check(path: str, capture: sun.Capture | None = None) -> DaylightCheck | None:
    exp = read_exposure(path)
    if exp is None:
        return None
    capture = capture or sun.read_capture(path)
    res = DaylightCheck(exp)
    ev = exp.ev100 if exp.ev100 is not None else exp.ev_brightness
    res.ev = ev
    times = capture.times_utc() if capture.has_place else []
    if not times:
        res.detail = f"Scene EV {ev:.1f} at ISO 100; no time and place to compare with the sun."
        return res
    verdicts = []
    for t, label in times:
        elev, _ = sun.solar_position(t, capture.lat, capture.lon)
        res.times.append((label, elev))
        verdicts.append(judge(ev, elev))
    scene = describe_ev(ev)
    sunpos = "; ".join(f"{e:+.0f} degrees by the {lab}" for lab, e in res.times)
    flash = " The flash fired." if exp.flash else ""
    if all(v == "inconsistent" for v in verdicts):
        res.status = "inconsistent"
        res.detail = (
            f"The exposure settings meter a {scene} scene (EV {ev:.1f} at ISO 100), but the sun stood at {sunpos} "
            f"below or near the horizon: too bright for that hour. The time, date, place or time zone was changed, or the "
            f"camera clock was wrong.{flash}"
        )
    elif any(v == "inconsistent" for v in verdicts):
        res.status = "not checked"
        res.detail = (
            f"EV {ev:.1f} ({scene}) fits the sun ({sunpos}) only under some of the possible time zones; store or "
            "establish the zone to decide."
        )
    else:
        res.status = "consistent"
        res.detail = f"EV {ev:.1f} at ISO 100 ({scene}) is possible with the sun at {sunpos}.{flash}"
    if exp.ev100 is not None and exp.ev_brightness is not None and abs(exp.ev100 - exp.ev_brightness) > 3:
        res.detail += (
            f" The stored brightness value gives EV {exp.ev_brightness:.1f}, far from the settings' {exp.ev100:.1f}: "
            "one of them was edited, or the camera computes it differently."
        )
    return res


def describe_ev(ev: float) -> str:
    if ev >= 14:
        return "sunlit"
    if ev >= 11:
        return "daylight"
    if ev >= 8:
        return "bright indoor or dusk"
    if ev >= 4:
        return "indoor or night street"
    return "dark"
