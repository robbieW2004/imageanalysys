import os
import shutil
import subprocess

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from gui.sherloq_app.core import claims as C

EXIFTOOL = os.path.join(os.path.dirname(__file__), "..", "gui", "pyexiftool", "exiftool", "linux", "exiftool")
needs_exiftool = pytest.mark.skipif(not (shutil.which("perl") and os.path.exists(EXIFTOOL)), reason="needs perl and ExifTool")

# camera like tables: libjpeg's quality 94 tables with a few entries changed,
# which matches libjpeg at no quality
_Q94 = [
    [2, 1, 1, 2, 3, 5, 6, 7, 1, 1, 2, 2, 3, 7, 7, 7, 2, 2, 2, 3, 5, 7, 8, 7, 2, 2, 3, 3, 6, 10, 10, 7,
     2, 3, 4, 7, 8, 13, 12, 9, 3, 4, 7, 8, 10, 12, 14, 11, 6, 8, 9, 10, 12, 15, 14, 12, 9, 11, 11, 12, 13, 12, 12, 12],
    [2, 2, 3, 6, 12, 12, 12, 12, 2, 3, 3, 8, 12, 12, 12, 12, 3, 3, 7, 12, 12, 12, 12, 12, 6, 8, 12, 12, 12, 12, 12, 12,
     12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
]  # fmt: skip
CAMERA_TABLES = [list(t) for t in _Q94]
CAMERA_TABLES[0][9] += 1
CAMERA_TABLES[0][40] += 2
CAMERA_TABLES[1][20] += 1


def _scene(seed=0, shape=(480, 640)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 40, shape[1] // 40, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def _exif(w, h, software=None, modified="2024:05:01 10:00:00"):
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "Acme", "Shooter 9"
    exif[0x0132] = modified
    if software:
        exif[0x0131] = software
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = "2024:05:01 10:00:00"
    sub[0xA002], sub[0xA003] = w, h
    return exif


def _camera_file(tmp_path, rgb, name="cam.jpg", thumb_from=None, **exif_kw):
    p = str(tmp_path / name)
    h, w = rgb.shape[:2]
    Image.fromarray(rgb).save(p, "JPEG", qtables=CAMERA_TABLES, exif=_exif(w, h, **exif_kw))
    t = str(tmp_path / "thumb.jpg")
    src = rgb if thumb_from is None else thumb_from
    Image.fromarray(src).resize((160, 120), Image.LANCZOS).save(t, "JPEG", quality=80)
    subprocess.run(["perl", EXIFTOOL, "-q", "-overwrite_original", "-JFIF:all=", f"-ThumbnailImage<={t}", p], check=True)
    return p


def _statuses(rep):
    return {r.check: r.status for r in rep.rows}


@needs_exiftool
def test_camera_like_file_has_no_inconsistencies(tmp_path):
    rgb = _scene(1)
    p = _camera_file(tmp_path, rgb)
    rep = C.assess(cv.imread(p), p)
    st = _statuses(rep)
    assert not rep.inconsistencies, [r.detail for r in rep.inconsistencies]
    assert st["Encoder signature"] == C.CONSISTENT
    assert st["Embedded preview"] == C.CONSISTENT
    assert st["Stored dimensions"] == C.CONSISTENT
    assert "Acme Shooter 9" in rep.rows[0].claim


@needs_exiftool
def test_edited_file_contradicts_its_claims(tmp_path):
    rgb = _scene(2)
    edited = rgb.copy()
    edited[300:420, 420:580] = _scene(9)[:120, :160]
    p = _camera_file(tmp_path, edited, thumb_from=rgb, modified="2024:05:03 18:22:10")
    st = _statuses(C.assess(cv.imread(p), p))
    assert st["Embedded preview"] == C.INCONSISTENT
    assert st["Modification time"] == C.INCONSISTENT


def test_software_resave_is_flagged(tmp_path):
    rgb = _scene(3)
    p = str(tmp_path / "resaved.jpg")
    h, w = rgb.shape[:2]
    Image.fromarray(rgb[:400]).save(p, "JPEG", quality=88, exif=_exif(w, h, software="Adobe Photoshop 25.0"))
    rep = C.assess(cv.imread(p), p)
    st = _statuses(rep)
    assert st["Encoder signature"] == C.INCONSISTENT
    assert st["EXIF software"] == C.INCONSISTENT
    assert st["Stored dimensions"] == C.INCONSISTENT  # EXIF says 640x480, image is 640x400
    html = C.to_html(rep, "resaved.jpg")
    assert "inconsistencies" in html and "<table" in html


def test_png_without_metadata(tmp_path):
    p = str(tmp_path / "x.png")
    cv.imwrite(p, _scene(4))
    rep = C.assess(cv.imread(p), p)
    assert _statuses(rep)["File format"] == C.INFO
    assert not rep.inconsistencies
