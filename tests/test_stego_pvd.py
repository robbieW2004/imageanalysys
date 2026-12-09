"""Tests for PVD steganalysis."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import stego_pvd as PV


def natural(seed=0, h=384, w=512, gray=False):
    rng = np.random.default_rng(seed)
    base = rng.normal(128, 45, (h // 12, w // 12, 3))
    img = cv.resize(base, (w, h), interpolation=cv.INTER_CUBIC) + rng.normal(0, 4, (h, w, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY) if gray else img


def capacity(img, channel, order, table):
    plane = PV.channels_of(img)[channel]
    return len(PV.read_sequence(PV.sequence(plane, order)[0], table))


def test_roundtrip_every_layout():
    img = natural(1)
    msg = b"pixel value differencing " * 30
    for ch, order, table in (("G", "rows", "wide"), ("B", "columns", "narrow"), ("RGB", "rows", "wide")):
        marked = PV.embed(img, msg, ch, order, table)
        res = PV.PVDResult(ch, order, table, 0.0, 0.0, None, None)
        assert PV.read_stream(PV.channels_of(marked), res, len(msg))[: len(msg)] == msg


def test_falling_off_check_survives_embedding():
    img = natural(2)
    img[:40] = 252  # near white: many pairs must be skipped
    msg = bytes(range(256)) * 8
    marked = PV.embed(img, msg, "R", "rows", "wide")
    res = PV.PVDResult("R", "rows", "wide", 0.0, 0.0, None, None)
    assert PV.read_stream(PV.channels_of(marked), res, len(msg))[: len(msg)] == msg


def test_clean_image_not_flagged():
    rep = PV.analyse(natural(3))
    assert not rep.flagged
    rep = PV.analyse(natural(4, gray=True))
    assert not rep.flagged


def test_full_embedding_detected_with_layout():
    img = natural(5)
    data = np.random.default_rng(5).integers(0, 256, capacity(img, "G", "rows", "wide"), dtype=np.uint8).tobytes()
    rep = PV.analyse(PV.embed(img, data, "G", "rows", "wide"))
    assert rep.flagged
    b = rep.best
    assert (b.channel, b.order, b.table) == ("G", "rows", "wide")
    assert b.rate > 0.6


def test_short_text_found_in_first_part():
    img = natural(6)
    n = capacity(img, "R", "columns", "narrow") // 8
    text = (b"The meeting is moved to Thursday at noon. " * 400)[:n]
    rep = PV.analyse(PV.embed(img, text, "R", "columns", "narrow"))
    assert rep.flagged and rep.best.prefix < 1
    assert rep.kind.startswith("text")
    assert "meeting" in rep.preview


def test_gray_image():
    img = natural(7, gray=True)
    data = np.random.default_rng(7).integers(0, 256, capacity(img, "Gray", "rows", "narrow") // 2, dtype=np.uint8).tobytes()
    rep = PV.analyse(PV.embed(img, data, "Gray", "rows", "narrow"))
    assert rep.flagged and rep.best.channel == "Gray"


def test_small_image_skipped():
    rep = PV.analyse(natural(8, 96, 96))
    assert not rep.flagged and rep.best is None
    assert "Too few" in rep.summary()
