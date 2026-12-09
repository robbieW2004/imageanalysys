"""Tests for the exposure against sun elevation check."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from gui.sherloq_app.core import claims, daylight, sun


def write(path, when, f_number=8.0, exposure=1 / 500, iso=100, lat=(52, 22, 0), lon=(4, 54, 0), gps_utc=None, flash=0):
    img = Image.fromarray(np.full((64, 64, 3), 128, np.uint8))
    exif = Image.Exif()
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = when.strftime("%Y:%m:%d %H:%M:%S")
    sub[0x829D] = IFDRational(int(f_number * 10), 10)
    sub[0x829A] = IFDRational(1, int(round(1 / exposure)))
    sub[0x8827] = iso
    sub[0x9209] = flash
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", tuple(IFDRational(v, 1) for v in lat)
    gps[3], gps[4] = "E", tuple(IFDRational(v, 1) for v in lon)
    if gps_utc is not None:
        gps[29] = gps_utc.strftime("%Y:%m:%d")
        gps[7] = (IFDRational(gps_utc.hour, 1), IFDRational(gps_utc.minute, 1), IFDRational(gps_utc.second, 1))
    img.save(path, exif=exif)
    return path


def test_ev100():
    e = daylight.Exposure(f_number=16, exposure_time=1 / 100, iso=100)
    assert abs(e.ev100 - np.log2(256 * 100)) < 1e-9  # sunny 16: about EV 14.6
    e.bias = -1
    assert abs(e.ev100 - (np.log2(25600) - 1)) < 1e-9


def test_sunny_noon_consistent(tmp_path):
    utc = datetime(2024, 6, 21, 11, 0, tzinfo=timezone.utc)  # Amsterdam, local 13:00
    p = write(str(tmp_path / "noon.jpg"), datetime(2024, 6, 21, 13, 0), f_number=11, exposure=1 / 250, gps_utc=utc)
    res = daylight.check(p)
    assert res.status == "consistent"
    assert res.ev > 14 and res.times[0][1] > 50


def test_sunny_settings_at_midnight_inconsistent(tmp_path):
    utc = datetime(2024, 1, 15, 23, 0, tzinfo=timezone.utc)
    p = write(str(tmp_path / "night.jpg"), datetime(2024, 1, 16, 0, 0), f_number=11, exposure=1 / 250, gps_utc=utc)
    res = daylight.check(p)
    assert res.status == "inconsistent"
    assert res.times[0][1] < -40


def test_dark_exposure_at_night_consistent(tmp_path):
    utc = datetime(2024, 1, 15, 23, 0, tzinfo=timezone.utc)
    p = write(str(tmp_path / "street.jpg"), datetime(2024, 1, 16, 0, 0), f_number=2, exposure=1 / 15, iso=1600, gps_utc=utc)
    assert daylight.check(p).status == "consistent"


def test_unknown_zone_tries_both_offsets(tmp_path):
    # no GPS time: zone from longitude (UTC+0) and one hour later; 17:30 local in December is dusk in Amsterdam
    p = write(str(tmp_path / "dusk.jpg"), datetime(2024, 12, 10, 17, 30), f_number=11, exposure=1 / 250)
    res = daylight.check(p)
    assert len(res.times) == 2
    assert res.status in ("inconsistent", "not checked")


def test_no_exposure_data(tmp_path):
    p = str(tmp_path / "plain.png")
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(p)
    assert daylight.check(p) is None


def test_claims_row(tmp_path):
    utc = datetime(2024, 1, 15, 23, 0, tzinfo=timezone.utc)
    p = write(str(tmp_path / "night2.jpg"), datetime(2024, 1, 16, 0, 0), f_number=11, exposure=1 / 250, gps_utc=utc)
    img = np.full((64, 64, 3), 128, np.uint8)
    rep = claims.assess(img, p)
    rows = [r for r in rep.rows if r.check == "Exposure against the sun"]
    assert rows and rows[0].status == claims.INCONSISTENT


def test_empty_gps_ignored(tmp_path):
    p = write(str(tmp_path / "zero.jpg"), datetime(2024, 6, 21, 13, 0), lat=(0, 0, 0), lon=(0, 0, 0))
    assert not sun.read_capture(p).has_place
