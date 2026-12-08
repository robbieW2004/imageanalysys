import cv2 as cv
import numpy as np

from gui.sherloq_app.core import metadata as M


def _scene(seed=0, shape=(480, 640)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 40, shape[1] // 40, 3)).astype(np.float32)
    return cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC).astype(np.uint8)


def _with_thumbnail(main: np.ndarray, thumb: np.ndarray, order: str = "little") -> bytes:
    """JPEG bytes with an EXIF APP1 whose IFD1 points at ``thumb``."""
    tb = cv.imencode(".jpg", thumb)[1].tobytes()
    bo = "II" if order == "little" else "MM"
    u16 = lambda v: v.to_bytes(2, order)  # noqa: E731
    u32 = lambda v: v.to_bytes(4, order)  # noqa: E731
    ifd0 = u16(0) + u32(8 + 6)  # no entries, next IFD right after
    ifd1_entries = [(0x0201, 4, 1, 8 + 6 + 2 + 24 + 4), (0x0202, 4, 1, len(tb))]
    ifd1 = u16(len(ifd1_entries)) + b"".join(u16(t) + u16(ty) + u32(c) + u32(v) for t, ty, c, v in ifd1_entries) + u32(0)
    tiff = bo.encode() + u16(42) + u32(8) + ifd0 + ifd1 + tb
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    body = cv.imencode(".jpg", main, [cv.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    return body[:2] + app1 + body[2:]


def test_extracts_thumbnail_both_byte_orders():
    main = _scene()
    thumb = cv.resize(main, (160, 120), interpolation=cv.INTER_AREA)
    for order in ("little", "big"):
        raw = M.exif_thumbnail(_with_thumbnail(main, thumb, order))
        assert raw is not None and raw.startswith(b"\xff\xd8")
    assert M.exif_thumbnail(cv.imencode(".jpg", main)[1].tobytes()) is None


def test_matching_thumbnail_is_consistent():
    main = _scene(1)
    data = _with_thumbnail(main, cv.resize(main, (160, 120), interpolation=cv.INTER_AREA))
    check = M.compare_thumbnail(data, cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR))
    assert check.present and check.consistent is True and check.correlation > 0.98


def test_edited_main_image_is_caught_and_located():
    main = _scene(2)
    thumb = cv.resize(main, (160, 120), interpolation=cv.INTER_AREA)
    edited = main.copy()
    edited[300:420, 420:580] = _scene(9)[:120, :160]  # replaced region, preview kept
    data = _with_thumbnail(edited, thumb)
    check = M.compare_thumbnail(data, edited)
    assert check.consistent is False
    x, y, _ = check.worst_block
    assert 400 <= x <= 600 and 280 <= y <= 440


def test_crop_changes_aspect_and_letterbox_is_ignored():
    main = _scene(3, (360, 640))  # 16:9
    boxed = np.zeros((120, 160, 3), np.uint8)
    boxed[15:105] = cv.resize(main, (160, 90), interpolation=cv.INTER_AREA)  # 4:3 preview with bars
    data = _with_thumbnail(main, boxed)
    assert M.compare_thumbnail(data, main).consistent is True
    # cropped to 4:3: same aspect as the boxed preview, caught by its content
    cropped = main[:, :480]
    check = M.compare_thumbnail(_with_thumbnail(cropped, boxed), cropped)
    assert check.consistent is False and check.correlation < 0.9
    # cropped to a square: caught by the aspect ratio
    square = main[:, :360]
    plain = cv.resize(main, (160, 90), interpolation=cv.INTER_AREA)
    check = M.compare_thumbnail(_with_thumbnail(square, plain), square)
    assert check.consistent is False and check.aspect_difference > 0.03
