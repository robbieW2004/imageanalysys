"""Tests for BPCS steganalysis."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import stego_bpcs as BP


def natural(seed=0, h=384, w=512):
    rng = np.random.default_rng(seed)
    base = rng.normal(128, 45, (h // 16, w // 16, 3))
    img = cv.resize(base, (w, h), interpolation=cv.INTER_CUBIC) + rng.normal(0, 3, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_gray_code_roundtrip():
    x = np.arange(256, dtype=np.uint8)
    assert np.array_equal(BP.gray_decode(BP.gray_code(x)), x)


def test_embed_and_read_back():
    img = natural(1)
    msg = b"Bit plane complexity segmentation keeps the message in noisy blocks. " * 20
    for coding, k0 in (("gray", 34), ("binary", 28)):
        x = BP.embed(img[..., 1], msg, k0, coding)
        assert BP.read_stream(x, coding, k0, len(msg)) == msg


def test_complexity_of_extremes():
    flat = np.zeros((1, 8, 8), np.uint8)
    checker = BP.CHECKER[None]
    assert BP.complexity_counts(flat)[0] == 0
    assert BP.complexity_counts(checker)[0] == BP.MAXC


def test_clean_image_not_flagged():
    rep = BP.analyse(natural(2))
    assert not rep.flagged


def test_full_embedding_detected():
    img = natural(3, 512, 768)
    rng = np.random.default_rng(3)
    img[..., 1] = BP.embed(img[..., 1], b"", 34, "gray", rng)
    rep = BP.analyse(img)
    assert rep.flagged and rep.best.channel == "G"
    assert abs(rep.best.k0 - 34) <= 2


def test_short_text_is_read():
    img = natural(4)
    text = b"Meet at the north gate after dark. " * 30
    img[..., 2] = BP.embed(img[..., 2], text, 30, "binary")
    rep = BP.analyse(img)
    assert rep.kind.startswith("text")
    assert "north gate" in rep.preview
    assert rep.read[:2] == ("R", "binary") and rep.read[2] <= 30


def test_small_image_skipped():
    rep = BP.analyse(natural(5, 64, 64))
    assert rep.best is None and "Too few" in rep.summary()
