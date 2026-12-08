import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import filetype


@pytest.mark.parametrize(
    "ext,mime",
    [(".jpg", "image/jpeg"), (".png", "image/png"), (".bmp", "image/bmp"), (".tif", "image/tiff"), (".webp", "image/webp")],
)
def test_signature_detection_without_libmagic(tmp_path, monkeypatch, ext, mime):
    monkeypatch.setattr(filetype, "_magic", None)
    p = tmp_path / ("x.bin")  # wrong extension on purpose: content decides
    ok, buf = cv.imencode(ext, np.zeros((8, 8, 3), np.uint8))
    p.write_bytes(buf.tobytes())
    assert filetype.mime_type(str(p)) == mime


def test_heif_brand_and_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(filetype, "_magic", None)
    assert filetype.from_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00") == "image/heic"
    p = tmp_path / "notes.txt"
    p.write_bytes(b"hello")
    assert filetype.mime_type(str(p)) == "text/plain"  # falls back to the extension
