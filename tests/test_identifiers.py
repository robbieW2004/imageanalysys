"""Device Identifiers: tags, folder links and the counter order check."""

import os
import subprocess

import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import identifiers as ID
from gui.sherloq_app.core.utility import exiftool_exe

EXE = exiftool_exe()
pytestmark = pytest.mark.skipif(not EXE, reason="ExifTool is not available")


def _photo(path, seed):
    img = np.random.default_rng(seed).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    cv.imwrite(path, img)


def _tag(path, **tags):
    args = [EXE, "-overwrite_original", "-q"] + [f"-{k}={v}" for k, v in tags.items()] + [path]
    subprocess.run(args, check=True, capture_output=True)


@pytest.fixture
def folder(tmp_path):
    shots = [
        ("a.jpg", "2023:05:01 10:00:00", 100, "111222"),
        ("b.jpg", "2023:05:01 11:00:00", 101, "111222"),
        ("c.jpg", "2023:04:01 09:00:00", 102, "111222"),  # later count, earlier date
        ("d.jpg", "2023:05:02 08:00:00", 5, "999000"),
    ]
    for i, (name, when, count, serial) in enumerate(shots):
        p = str(tmp_path / name)
        _photo(p, i)
        _tag(p, **{"ExifIFD:SerialNumber": serial, "ExifIFD:DateTimeOriginal": when, "XMP-aux:ImageNumber": count,
                   "IFD0:Make": "Acme", "IFD0:Model": "Cam 1", "IFD0:Artist": "J. Doe" if name != "d.jpg" else "X"})
    return tmp_path


def test_file_identifiers(folder):
    r = ID.analyse_file(str(folder / "a.jpg"), EXE)
    cats = {(i.category, i.tag.split(":")[-1], i.value) for i in r.idents}
    assert ("Camera body", "SerialNumber", "111222") in cats
    assert ("Counters", "ImageNumber", "100") in cats
    assert ("Person", "Artist", "J. Doe") in cats


def test_links_and_counter_order(folder):
    records = ID.analyse_folder(str(folder), EXE)
    assert len(records) == 4
    links = {(lk.tag, lk.value): [os.path.basename(f) for f in lk.files] for lk in ID.links(records)}
    assert links[("SerialNumber", "111222")] == ["a.jpg", "b.jpg", "c.jpg"]
    assert links[("Artist", "J. Doe")] == ["a.jpg", "b.jpg", "c.jpg"]
    probs = ID.counter_order(records)
    assert len(probs) == 1
    p = probs[0]
    assert p.earlier[0] == "b.jpg" and p.later[0] == "c.jpg" and p.counter == "ImageNumber"


def test_widget(folder):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from gui.sherloq_app.tools.metadata.identifiers import IdentifiersWidget

    w = IdentifiersWidget(str(folder / "c.jpg"))
    assert w.table.rowCount() >= 3
    w.link_folder()
    app.processEvents()
    html = w.report.toHtml()
    assert "a.jpg" in html and "disagree" in html
