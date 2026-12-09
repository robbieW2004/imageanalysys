"""Hiding tools: every method is read back by the matching detector."""

import os

import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import hide as H
from gui.sherloq_app.core import stego_text as ST


def _photo(seed=0, shape=(360, 480)):
    rng = np.random.default_rng(seed)
    base = cv.GaussianBlur(rng.random((shape[0] // 8, shape[1] // 8, 3)).astype(np.float32), (0, 0), 1.5)
    img = cv.resize(base, shape[::-1], interpolation=cv.INTER_CUBIC) * 200 + 25
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_lsb_write_is_read_by_lsb_extraction():
    img = _photo(1)
    msg = b"The eagle lands at dawn. " * 4
    for channels, bits, order, msb, header in [
        ("RGB", "b1", "rows", True, False),
        ("B", "b1+b2", "columns", False, True),
        ("BGR", "b2", "rows", True, True),
    ]:
        out = H.lsb_write(img, msg, channels, bits, order, msb, header)
        assert np.abs(out.astype(int) - img).max() <= 3
        ok, text = H.verify_lsb(H.png_bytes(out), msg)
        assert ok, (channels, bits, order, msb, header, text)


def test_lsb_matching_changes_by_one_and_reads_back():
    img = _photo(2)
    msg = b"matching keeps the histogram smooth"
    out = H.lsb_write(img, msg, "RGB", "b1", "rows", True, False, matching=True, rng=np.random.default_rng(0))
    assert np.abs(out.astype(int) - img).max() == 1
    assert H.verify_lsb(H.png_bytes(out), msg)[0]


def test_keyed_needs_the_password():
    img = _photo(3)
    msg = b"only with the key"
    out = H.keyed_write(img, msg, "s3cret", rng=np.random.default_rng(1))
    assert H.keyed_read(out, "s3cret") == msg
    assert H.keyed_read(out, "s3cret!") is None
    assert H.keyed_read(img, "s3cret") is None


def test_qr_in_bit_planes_and_alpha_is_found():
    img = _photo(4)
    mask = H.qr_mask("hidden in plain sight", 3)
    y, x = H.busiest_position(img, mask.shape)
    for channel, bit, invert in [("Red", 0, False), ("Green", 1, True), ("Alpha", 0, False)]:
        out = H.hide_mask_in_plane(img, mask, channel, bit, y, x, invert)
        assert np.abs(out[:, :, :3].astype(int) - img).max() <= 1 << bit
        ok, text = H.verify_codes(out, "hidden in plain sight")
        assert ok, (channel, bit, invert, text)


def test_ean13_mask_has_the_check_digit_and_decodes():
    mask, digits = H.ean13_mask("590123412345", 4, 140)
    assert digits == "5901234123457"
    img = _photo(5, (400, 600))
    out = H.hide_mask_in_plane(img, mask, "Blue", 0, 40, 40)
    assert H.verify_codes(out, digits)[0]


def test_image_in_image_reveals_the_secret():
    cover, secret = _photo(6), _photo(7)
    out = H.image_in_image(cover, secret, 2)
    assert np.abs(out.astype(int) - cover).max() <= 3
    assert np.array_equal(out & 3, secret >> 6)
    rev = H.reveal_image(out, 2)
    assert np.corrcoef(rev.ravel().astype(float), secret.ravel().astype(float))[0, 1] > 0.7


def test_text_field_schemes_round_trip_in_png_and_jpeg():
    img = _photo(8)
    png = H.png_bytes(img)
    jpg = cv.imencode(".jpg", img)[1].tobytes()
    cover = "Morning light over the harbour, taken from the old pier while the boats were heading out."
    msg = "north gate"
    texts = [
        ST.encode_tags(cover, msg),
        ST.encode_selectors(cover, msg.encode()),
        ST.encode_zero_width(cover, msg.encode()),
        ST.encode_stegcloak(cover, msg),
        ST.encode_snow(cover, msg.encode()),
    ]
    for src, ext in ((png, "png"), (jpg, "jpg")):
        for t, m in [(t, msg) for t in texts] + [(ST.encode_homoglyphs(cover, b"gate"), "gate")]:
            data, got_ext = H.add_text_field(src, "Description", t)
            assert got_ext == ext
            assert cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR) is not None
            ok, text = H.verify_text(data, m)
            assert ok, (ext, ST.visible(t, 80), text)


def test_appended_zip_is_found():
    data = H.append_payload(H.png_bytes(_photo(9)), b"secret notes", "notes.txt", as_zip=True)
    ok, text = H.verify_file(data)
    assert ok, text


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_hiding_widgets_make_and_verify(app, tmp_path):
    from gui.sherloq_app.tools.hiding import methods as M

    img = _photo(10, (480, 640))
    img[40:200, 40:200] = cv.GaussianBlur(img[40:200, 40:200], (0, 0), 6)  # a flat area for the faint code
    path = str(tmp_path / "cover.png")
    cv.imwrite(path, img)
    secret = str(tmp_path / "secret.png")
    cv.imwrite(secret, _photo(11))
    for cls in (
        M.HideCodeWidget,
        M.HideLsbWidget,
        M.HideKeyedWidget,
        M.HideImageWidget,
        M.HideFaintWidget,
        M.HideTextWidget,
        M.HideAppendWidget,
        M.HideClassicWidget,
        M.HidePaletteWidget,
        M.HideDotsWidget,
        M.HideAdaptiveWidget,
    ):
        if cls is M.HideDotsWidget:
            page = np.full((900, 1300, 3), (238, 243, 246), np.uint8)
            cv.putText(page, "invoice total", (40, 200), cv.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30), 2)
            w = cls(None, page)
        else:
            w = cls(path, img)
        if cls is M.HideImageWidget:
            w.secret.path = secret
        if cls is M.HideFaintWidget:
            w.kind.setCurrentIndex(1)
            w.text.setPlainText("faint")
            w.amp.setValue(6)
        modes = range(4) if cls is M.HideClassicWidget else [None]
        for mode in modes:
            if mode is not None:
                w.method.setCurrentIndex(mode)
            w.run()
            assert w.result is not None, (cls.__name__, mode, w.status.text())
            assert w.result.data[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xfe", b"\xff\xd8\xff\xe1"), cls.__name__
            if w.result.verify is not None:
                ok, text = w.result.verify()
                assert ok, (cls.__name__, mode, text)


@pytest.mark.parametrize("order", ["colour path", "luminance"])
@pytest.mark.parametrize("password", ["", "pw"])
def test_palette_embed_reads_back_and_is_flagged(order, password):
    idx, pal = H.to_palette(_photo(12, (300, 400)), 128)
    cap = int(np.count_nonzero(idx >= 0)) // 8 - 4
    msg = bytes(np.random.default_rng(3).integers(0, 256, cap // 2, dtype=np.uint8))
    out = H.palette_embed(idx, pal, msg, order, password)
    # every pixel moves at most to the neighbouring colour of the order
    assert np.count_nonzero(out != idx) <= 8 * (len(msg) + 4)
    assert H.palette_extract(out, pal, order, password) == msg
    if password:
        assert H.palette_extract(out, pal, order, password + "x") != msg
    flagged, text = H.verify_palette(H.palette_png(out, pal), order)
    assert flagged, text
    clean, _ = H.verify_palette(H.palette_png(idx, pal), order)
    assert not clean


@pytest.mark.parametrize("dpi", [300, 600])
def test_tracking_dots_decode(dpi):
    page = np.full((900, 1300, 3), (238, 243, 246), np.uint8)
    for y in range(100, 880, 110):
        cv.putText(page, "invoice total 1234.56 paid", (40, y), cv.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30), 2, cv.LINE_AA)
    grid = H.docucolor_grid(42, 14, 9, 11, 2024, "21052857")
    out = H.tracking_dots(page, grid, dpi, strength=30)
    assert np.abs(out[..., 1:].astype(int) - page[..., 1:]).max() == 0  # only blue changes: yellow
    ok, text = H.verify_dots(out, dpi, (42, 14, 9, 11, 2024, "21052857"))
    assert ok, text
