"""JPEG coefficient codec and the JSteg, F5 and OutGuess hiders."""

import io
import os

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from gui.sherloq_app.core import hide_jpeg as HJ
from gui.sherloq_app.core import jpeg_codec as J
from gui.sherloq_app.core import stego_jpeg as SJ


def _photo(seed=0, shape=(360, 488)):
    rng = np.random.default_rng(seed)
    base = cv.GaussianBlur(rng.random((shape[0] // 8, shape[1] // 8, 3)).astype(np.float32), (0, 0), 1.5)
    img = cv.resize(base, shape[::-1], interpolation=cv.INTER_CUBIC) * 200 + 25
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _pil(img, **kw):
    b = io.BytesIO()
    Image.fromarray(img[:, :, ::-1]).save(b, "JPEG", **kw)
    return b.getvalue()


@pytest.mark.parametrize(
    "kw", [{"quality": 90}, {"quality": 75, "subsampling": 1}, {"quality": 95, "subsampling": 0}]
)
def test_read_write_reproduces_libjpeg_files(kw):
    img = _photo(1, (203, 301))  # not a multiple of the MCU
    data = _pil(img, **kw)
    j = J.read(data)
    out = J.write(j)
    assert np.array_equal(J.decode(out), J.decode(data))
    j2 = J.read(out)
    assert all(np.array_equal(a.coef, b.coef) for a, b in zip(j.components, j2.components))


def test_restart_markers_and_gray():
    img = _photo(2)
    _, enc = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 88, cv.IMWRITE_JPEG_RST_INTERVAL, 3])
    data = enc.tobytes()
    assert np.array_equal(J.decode(J.write(J.read(data))), J.decode(data))
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, enc = cv.imencode(".jpg", gray)
    j = J.read(enc.tobytes())
    assert len(j.components) == 1
    again = cv.imdecode(np.frombuffer(J.write(j), np.uint8), cv.IMREAD_GRAYSCALE)
    assert np.array_equal(again, cv.imdecode(enc, cv.IMREAD_GRAYSCALE))


def test_progressive_is_refused_and_recompressed():
    img = _photo(3)
    data = _pil(img, quality=85, progressive=True)
    with pytest.raises(J.JpegCodecError):
        J.read(data)
    j, note = J.load_cover(data, img, 85)
    assert "again" in note
    assert cv.PSNR(J.decode(J.write(j)), img) > 30


def _detect(data, tmp_path):
    p = str(tmp_path / "s.jpg")
    with open(p, "wb") as f:
        f.write(data)
    from gui.sherloq_app.core.jpeg import file_tables

    return SJ.analyse(cv.imread(p), file_tables(p)[0], "", SJ.file_luma(p))


@pytest.mark.parametrize("method", HJ.METHODS)
def test_hiders_read_back_and_are_detected_at_full_capacity(method, tmp_path):
    cover = J.write(J.from_image(_photo(4, (480, 640)), 80))
    rng = np.random.default_rng(5)
    j = J.read(cover)
    cap = HJ.capacity(j, method)
    payload = bytes(rng.integers(0, 256, cap, dtype=np.uint8))
    HJ.embed(j, method, payload, "pw")
    data = J.write(j)
    assert HJ.extract(J.read(data), method, "pw") == payload
    if method != "JSteg":
        assert HJ.extract(J.read(data), method, "wrong") != payload
    r = _detect(data, tmp_path)
    clean = _detect(cover, tmp_path)
    if method == "JSteg":
        assert r.jsteg_extent > 0.9 and clean.jsteg_extent < 0.05
    elif method == "F5":
        assert r.beta > SJ.BETA_FLAG > clean.beta
    else:
        assert r.og_score > SJ.OG_FLAG > clean.og_score


def test_f5_matrix_encoding_changes_few_coefficients():
    # fine quantization: few coefficients of 1 or -1, so shrinkage stays rare
    j = J.from_image(_photo(6, (480, 640)), 95)
    before = j.luma.coef.copy()
    msg = b"a short note, " * 15
    k, changes = HJ.f5_embed(j, msg, "pw")
    assert k >= 3
    # one bit per coefficient changes half the 32 + 8 * len bits even before
    # shrinkage; matrix encoding stays below that despite shrinkage
    assert changes < (32 + 8 * len(msg)) / 2
    assert int(np.count_nonzero(j.luma.coef != before)) == changes
    # magnitudes only go down
    moved = j.luma.coef != before
    assert np.all(np.abs(j.luma.coef[moved]) == np.abs(before[moved]) - 1)


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_jpeg_widget(app, tmp_path):
    from gui.sherloq_app.tools.hiding.methods import HideJpegWidget

    img = _photo(7, (480, 640))
    path = str(tmp_path / "cover.jpg")
    with open(path, "wb") as f:
        f.write(_pil(img, quality=85))
    w = HideJpegWidget(path, cv.imread(path))
    assert "own coefficients" in w.capacity.text()
    for i in range(3):
        w.method.setCurrentIndex(i)
        w.run()
        assert w.result is not None, w.status.text()
        assert w.result.data[:2] == b"\xff\xd8"
        ok, text = w.result.verify()
        assert ok, text


def test_mpo_camera_file(tmp_path):
    """Cameras that store a preview write MPO files (APP2 MPF): Pillow names
    them MPO, and the codec, tables and exact coefficients must still read."""
    from gui.sherloq_app.core.jpeg import file_tables

    img = Image.fromarray(cv.cvtColor(_photo(3), cv.COLOR_BGR2RGB))
    path = str(tmp_path / "camera.jpg")
    img.save(path, format="MPO", save_all=True, append_images=[img.resize((160, 120))], quality=90)
    with Image.open(path) as im:
        assert im.format == "MPO"
    tables = file_tables(path)
    assert tables is not None and 0 in tables
    assert SJ.file_luma(path) is not None
    exact = SJ.file_coefficients(path)
    assert exact is not None
    j = J.read(open(path, "rb").read())
    assert HJ.extract(J.read(J.write((HJ.embed(j, "JSteg", b"mpo", ""), j)[1])), "JSteg", "") == b"mpo"
