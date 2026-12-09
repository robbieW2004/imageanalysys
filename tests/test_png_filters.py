"""Tests for messages in PNG row filter types (Hidden Data)."""

from gui.sherloq_app.core import stego_file as SF


def _png_with_filters(message: bytes, width: int = 32) -> bytes:
    """A gray PNG whose rows use filter None (bit 0) or Sub (bit 1) by the message bits."""
    import struct
    import zlib

    import numpy as np

    bits = np.unpackbits(np.frombuffer(message, np.uint8))
    rng = np.random.default_rng(0)
    rows = []
    for b in bits:
        line = rng.integers(0, 256, width).astype(np.uint8)
        if b:
            sub = line.astype(np.int16) - np.r_[0, line[:-1]].astype(np.int16)
            rows.append(b"\x01" + (sub % 256).astype(np.uint8).tobytes())
        else:
            rows.append(b"\x00" + line.tobytes())
    raw = b"".join(rows)

    def chunk(t, body):
        return struct.pack(">I", len(body)) + t + body + struct.pack(">I", zlib.crc32(t + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, len(bits), 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def test_png_filter_type_message():
    import io

    from PIL import Image

    data = _png_with_filters(b"The key is under the blue mat.")
    Image.open(io.BytesIO(data)).load()  # a valid PNG
    rep = SF.analyse_bytes(data)
    hits = [f for f in rep.findings if f.title.startswith("Message in the row filter types")]
    assert hits and "blue mat" in hits[0].detail


def test_png_filter_types_of_normal_encoders_are_silent():
    import io

    import cv2 as cv
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(1)
    img = cv.GaussianBlur(rng.integers(0, 256, (300, 200, 3)).astype(np.uint8), (0, 0), 3)
    for data in (cv.imencode(".png", img)[1].tobytes(),):
        rep = SF.analyse_bytes(data)
        assert not [f for f in rep.findings if f.title.startswith("Message in the row filter types")]
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG", optimize=True)
    rep = SF.analyse_bytes(buf.getvalue())
    assert not [f for f in rep.findings if f.title.startswith("Message in the row filter types")]
