import cv2 as cv
import numpy as np
import skimage.data as data

from gui.sherloq_app.core import halftone as HT


def _screen(h, w, period, angle):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.radians(angle)
    u = xx * np.cos(a) + yy * np.sin(a)
    v = -xx * np.sin(a) + yy * np.cos(a)
    return (np.cos(2 * np.pi * u / period) + np.cos(2 * np.pi * v / period)) / 4 + 0.5


def _print(gray, period, angle, up=3):
    """Clustered dot print of a grey image rendered at `up` times, then scanned back (blur, noise, JPEG)."""
    h, w = gray.shape
    big = cv.resize(gray.astype(np.float32), (w * up, h * up))
    dots = (1 - big / 255) > _screen(h * up, w * up, period * up, angle)
    out = cv.resize(np.where(dots, 25, 240).astype(np.float32), (w, h), interpolation=cv.INTER_AREA)
    return out


def _scan(img, seed=0):
    img = cv.GaussianBlur(img, (0, 0), 0.7) + np.random.default_rng(seed).normal(0, 2, img.shape)
    img = cv.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])[1], cv.IMREAD_COLOR)


def _page():
    g = cv.cvtColor(data.astronaut(), cv.COLOR_RGB2GRAY).astype(np.float32)
    return cv.resize(g, (640, 640)) * 0.7 + 40  # keep tones printable


def test_screen_is_found_with_its_period():
    res = HT.analyse(_scan(_print(_page(), 6.4, 15)), dpi=600)
    assert res.found
    main = max(HT.fundamentals(res.peaks), key=lambda p: p.strength)
    assert abs(main.period - 6.4) < 0.15
    assert "per inch" in res.summary()
    assert not res.missing.any() and not res.foreign.any()


def test_photo_without_screen():
    img = cv.imdecode(cv.imencode(".jpg", data.astronaut()[..., ::-1], [cv.IMWRITE_JPEG_QUALITY, 85])[1], 1)
    res = HT.analyse(img)
    assert not res.found
    assert "does not apply" in res.summary()


def test_pasted_and_foreign_regions_are_marked():
    page = _page()
    printed = _print(page, 6.4, 15)
    x, y, s = 200, 260, 192
    digital = printed.copy()
    digital[y : y + s, x : x + s] = page[y : y + s, x : x + s]
    res = HT.analyse(_scan(digital))
    m = res.mask("missing") | res.mask("foreign")
    assert m[y : y + s, x : x + s].mean() > 0.4
    outside = m.copy()
    outside[y - 64 : y + s + 64, x - 64 : x + s + 64] = False
    assert not outside.any()
    other = _print(page, 4.5, 50)
    foreign = printed.copy()
    foreign[y : y + s, x : x + s] = other[y : y + s, x : x + s]
    res = HT.analyse(_scan(foreign, 1))
    m = res.mask("missing") | res.mask("foreign")
    assert m[y : y + s, x : x + s].mean() > 0.4


def test_fundamentals_drop_harmonics():
    peaks = [HT.Peak(-8, -8, 20), HT.Peak(-8, 8, 20), HT.Peak(0, 16, 25), HT.Peak(-16, 0, 25)]
    f = HT.fundamentals(peaks)
    assert {(p.fy, p.fx) for p in f} == {(-8, -8), (-8, 8)}
