"""Embedded Media: payload discovery, decoding and the comparison with the main picture."""

import os

import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import embedded as EM


def _scene(seed=0, shape=(900, 1350)):
    rng = np.random.default_rng(seed)
    base = cv.GaussianBlur(rng.random((shape[0] // 30, shape[1] // 30, 3)).astype(np.float32), (0, 0), 1.2)
    img = cv.resize(base, shape[::-1], interpolation=cv.INTER_CUBIC) * 200 + 25
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, shape[1])), int(rng.integers(0, shape[0])))
        cv.circle(img, p, int(rng.integers(10, 60)), c, -1)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jpg(img, q=90):
    return cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def test_compare_verdicts():
    main = _scene(1)
    preview = cv.resize(main, (640, 427), interpolation=cv.INTER_AREA)
    assert EM.compare(main, preview).verdict == "same"
    edited = main.copy()
    cv.rectangle(edited, (500, 300), (800, 550), (30, 140, 40), -1)
    c = EM.compare(edited, preview)
    assert c.verdict == "same, regions differ"
    ys, xs = np.nonzero(c.diff)
    assert 450 < xs.mean() < 850 and 250 < ys.mean() < 600
    crop = main[150:750, 300:1200]
    c = EM.compare(crop, preview)
    assert c.verdict == "crop" and c.box is not None
    x, y, w, h = c.box
    assert abs(x - 300 * 640 / 1350) < 12 and abs(w - 900 * 640 / 1350) < 16
    assert EM.compare(np.rot90(main).copy(), preview).verdict == "same"
    assert EM.compare(_scene(2), preview).verdict == "different"
    assert EM.compare(main, np.zeros((120, 160, 3), np.uint8)).verdict == "blank"


def test_letterboxed_thumbnail():
    main = _scene(3, (800, 1200))
    thumb = np.zeros((120, 160, 3), np.uint8)
    thumb[7:113] = cv.resize(main, (160, 106), interpolation=cv.INTER_AREA)
    c = EM.compare(main, thumb)
    assert c.verdict == "same", c.detail


def test_appended_payloads_and_video(tmp_path):
    main = _scene(4)
    edited = main.copy()
    cv.circle(edited, (700, 450), 150, (250, 250, 250), -1)
    clip = str(tmp_path / "clip.mp4")
    vw = cv.VideoWriter(clip, cv.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for k in range(12):
        f = np.full((120, 160, 3), 20 * k, np.uint8)
        vw.write(f)
    vw.release()
    video = open(clip, "rb").read()
    data = _jpg(edited) + _jpg(cv.resize(main, (1200, 800))) + video
    path = str(tmp_path / "photo.jpg")
    with open(path, "wb") as f:
        f.write(data)
    items = EM.analyse(path, cv.imread(path), exe=None)
    kinds = [it.kind for it in items]
    assert kinds == ["jpeg", "mp4"], kinds
    assert items[0].comparison.verdict == "same, regions differ"
    assert items[0].offset == len(_jpg(edited))
    assert len(items[1].frames) >= 2
    assert items[1].frames[-1].mean() > items[1].frames[0].mean()


def test_jpeg_end_at_file_end():
    from gui.sherloq_app.core.stego_file import jpeg_end

    data = _jpg(_scene(5, (64, 64)))
    assert jpeg_end(data, 0) == len(data)


def test_exiftool_payloads():
    from gui.sherloq_app.core.utility import exiftool_exe

    exe = exiftool_exe()
    sample = os.path.join("gui", "pyexiftool", "exiftool", "linux", "t", "images", "ExifTool.jpg")
    if not exe or not os.path.exists(sample):
        pytest.skip("ExifTool or its sample images are not available")
    items = EM.find(sample, exe)
    assert any(it.kind == "jpeg" and it.image is not None for it in items)


def test_widget(tmp_path):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from gui.sherloq_app.tools.metadata.embedded import EmbeddedWidget

    main = _scene(6)
    edited = main.copy()
    cv.rectangle(edited, (200, 200), (500, 400), (0, 0, 0), -1)
    path = str(tmp_path / "photo.jpg")
    with open(path, "wb") as f:
        f.write(_jpg(edited) + _jpg(cv.resize(main, (900, 600))))
    w = EmbeddedWidget(path, cv.imread(path))
    assert w.table.rowCount() >= 1
    assert "disagree" in w.summary.text()
    for mode in range(3):
        w.view.setCurrentIndex(mode)
        app.processEvents()
