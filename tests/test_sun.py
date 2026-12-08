from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from gui.sherloq_app.core import sun


def _max_over_day(day, lat, lon):
    best = (-99, 0, None)
    t = day
    while t < day + timedelta(days=1):
        el, az = sun.solar_position(t, lat, lon)
        if el > best[0]:
            best = (el, az, t)
        t += timedelta(minutes=1)
    return best


def test_noon_elevation_amsterdam_midsummer():
    # 90 - latitude + obliquity (23.44) at the June solstice
    el, az, t = _max_over_day(datetime(2024, 6, 21, tzinfo=timezone.utc), 52.37, 4.90)
    assert el == pytest.approx(90 - 52.37 + 23.44, abs=0.2)
    assert az == pytest.approx(180, abs=1.5)
    assert 11 <= t.hour <= 12  # solar noon about 11:42 UTC


def test_noon_elevation_sydney_midwinter():
    el, az, _ = _max_over_day(datetime(2024, 6, 20, 12, tzinfo=timezone.utc), -33.87, 151.21)
    assert el == pytest.approx(90 - 33.87 - 23.44, abs=0.2)
    assert min(az, 360 - az) < 1.5  # due north


def test_equinox_equator():
    el, _, _ = _max_over_day(datetime(2024, 3, 20, tzinfo=timezone.utc), 0.0, 0.0)
    assert el > 89.4
    # sunrise in the east
    for minute in range(5 * 60, 7 * 60):
        t = datetime(2024, 3, 20, tzinfo=timezone.utc) + timedelta(minutes=minute)
        el, az = sun.solar_position(t, 0.0, 0.0)
        if el > 0:
            assert az == pytest.approx(90, abs=1.5)
            break


def test_naive_time_rejected():
    with pytest.raises(ValueError):
        sun.solar_position(datetime(2024, 1, 1), 0, 0)


def test_capture_times():
    cap = sun.Capture(local_time=datetime(2024, 6, 21, 14, 0), lat=52.0, lon=5.0)
    times = cap.times_utc()
    assert [t.utcoffset() for t, _ in times] == [timedelta(0), timedelta(hours=1)]
    cap.utc_offset = timedelta(hours=2)
    (t, label), = cap.times_utc()
    assert t.astimezone(timezone.utc).hour == 12 and "+02:00" in label
    cap.gps_time = datetime(2024, 6, 21, 12, 1, tzinfo=timezone.utc)
    assert cap.times_utc()[0][1] == "GPS time (UTC)"


def _camera(pitch_deg, roll_deg):
    r0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # heading north, level
    p, r = np.radians(pitch_deg), np.radians(roll_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return rz @ rx @ r0


@pytest.mark.parametrize("pitch,roll,elev,azim", [(-10, 5, 35, 40), (8, -3, 20, -25), (0, 0, 55, 10)])
def test_light_range_recovers_sun_from_projection(pitch, roll, elev, azim):
    K = sun.intrinsics(1200, 800, 1000.0)
    R = _camera(pitch, roll)
    e, a = np.radians(elev), np.radians(azim)
    s = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    v = K @ R @ s
    behind = v[2] < 0
    v2 = v[:2] / v[2]
    vz = K @ R @ np.array([0, 0, 1.0])
    up = sun.up_direction(K, vz)
    poly = np.array([v2 + [-1, -1], v2 + [1, -1], v2 + [1, 1], v2 + [-1, 1]])
    rng = sun.light_range(poly, behind, K, up)
    assert rng.elevation[0] - 0.2 <= elev <= rng.elevation[1] + 0.2
    assert sun.arc_contains(rng.azimuth, azim % 360, 0.3)


def test_focal_from_35mm():
    assert sun.focal_from_35mm(36, 4000, 3000) == pytest.approx(4000)


def test_check_flags_mismatch():
    cap = sun.Capture(gps_time=datetime(2024, 6, 21, 11, 42, tzinfo=timezone.utc), lat=52.37, lon=4.90)
    good = sun.LightRange((55.0, 65.0), None, False)
    bad = sun.LightRange((10.0, 20.0), None, False)
    assert sun.check(cap, [good]).consistent is True
    assert sun.check(cap, [bad]).consistent is False
    assert sun.check(sun.Capture(), [good]).consistent is None


def test_read_capture_from_exif(tmp_path):
    from PIL import Image

    img = Image.new("RGB", (64, 48), "gray")
    exif = Image.Exif()
    exif[0x0132] = "2024:06:21 13:42:00"
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = "2024:06:21 13:42:00"
    sub[0x9011] = "+02:00"
    sub[0xA405] = 28
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", (52.0, 22.0, 12.0)
    gps[3], gps[4] = "E", (4.0, 54.0, 0.0)
    gps[16], gps[17] = "T", 135.0
    p = str(tmp_path / "x.jpg")
    img.save(p, exif=exif)
    cap = sun.read_capture(p)
    assert cap.local_time == datetime(2024, 6, 21, 13, 42)
    assert cap.utc_offset == timedelta(hours=2)
    assert cap.lat == pytest.approx(52.37) and cap.lon == pytest.approx(4.9)
    assert cap.heading == 135.0 and cap.heading_ref == "T" and cap.focal_35mm == 28
