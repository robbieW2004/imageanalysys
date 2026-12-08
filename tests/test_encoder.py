import io

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from gui.sherloq_app.core import encoder as E


def _img():
    rng = np.random.default_rng(0)
    return (rng.uniform(0, 255, (64, 96, 3))).astype(np.uint8)


def _pil_bytes(**kw):
    buf = io.BytesIO()
    Image.fromarray(_img()).save(buf, "JPEG", **kw)
    return buf.getvalue()


def test_opencv_default_is_standard_libjpeg():
    data = cv.imencode(".jpg", _img(), [cv.IMWRITE_JPEG_QUALITY, 83])[1].tobytes()
    sig, segs = E.parse(data)
    assert sig.huffman == "standard"
    assert sig.coding == "baseline" and sig.subsampling == "4:2:0"
    assert (sig.width, sig.height, sig.components) == (96, 64, 3)
    assert sig.app_order == ["APP0:JFIF"]
    assert segs[0].label == "SOI" and segs[-1].label == "EOI"
    texts = " ".join(o.text for o in E.describe(sig))
    assert "standard tables at quality 83" in texts


def test_pillow_options_are_visible():
    opt, _ = E.parse(_pil_bytes(quality=90, optimize=True))
    assert opt.huffman == "optimized"
    prog, _ = E.parse(_pil_bytes(quality=90, progressive=True))
    assert prog.coding == "progressive"
    full, _ = E.parse(_pil_bytes(quality=90, subsampling=0))
    assert full.subsampling == "4:4:4"
    plain, _ = E.parse(_pil_bytes(quality=90))
    assert plain.huffman == "standard"


def test_camera_like_layout_comment_and_trailer():
    data = cv.imencode(".jpg", _img())[1].tobytes()
    exif = b"Exif\x00\x00" + b"II*\x00\x08\x00\x00\x00" + b"\x00\x00"
    app1 = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
    com = b"\xff\xfe" + (7).to_bytes(2, "big") + b"hello"
    # replace the JFIF APP0 with an Exif APP1, add a comment and trailing data
    app0_len = int.from_bytes(data[4:6], "big")
    body = data[4 + app0_len :]
    crafted = b"\xff\xd8" + app1 + com + body + b"EXTRA"
    sig, _ = E.parse(crafted)
    assert sig.app_order == ["APP1:Exif"]
    assert sig.comment == "hello"
    assert sig.trailer_bytes == 5
    meanings = " ".join(o.meaning for o in E.describe(sig))
    assert "cameras and phones" in meanings and "Appended data" in meanings


def test_not_jpeg():
    with pytest.raises(ValueError):
        E.parse(b"\x89PNG\r\n")


def test_library_and_matching(tmp_path):
    lib = str(tmp_path / "lib.json")
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    a.write_bytes(_pil_bytes(quality=90, optimize=True))
    b.write_bytes(cv.imencode(".jpg", _img(), [cv.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
    E.add_reference("Pillow q90 optimized", str(a), lib)
    E.add_reference("OpenCV q75", str(b), lib)
    refs = E.load_library(lib)
    assert [r.label for r in refs] == ["Pillow q90 optimized", "OpenCV q75"]
    other = tmp_path / "c.jpg"
    buf = io.BytesIO()
    Image.fromarray(np.flipud(_img())).save(buf, "JPEG", quality=90, optimize=True)
    other.write_bytes(buf.getvalue())
    sig, _ = E.read(str(other))
    best = E.match(sig, refs)
    assert best[0].label == "Pillow q90 optimized" and best[0].score == pytest.approx(1.0)
    assert best[1].score < 0.6 and "quantization tables" in best[1].different
