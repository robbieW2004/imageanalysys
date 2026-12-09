import cv2 as cv
import numpy as np

from gui.sherloq_app.core import jpeg_compat as JC


def _natural(seed, shape=(480, 640)):
    rng = np.random.default_rng(seed)
    img = np.zeros((*shape, 3), np.float32)
    for cell, amp in ((64, 50), (16, 30), (4, 15)):
        small = rng.uniform(-1, 1, (shape[0] // cell + 2, shape[1] // cell + 2, 3)).astype(np.float32)
        img += amp * cv.resize(small, (shape[1] + 2 * cell, shape[0] + 2 * cell), interpolation=cv.INTER_CUBIC)[
            cell : cell + shape[0], cell : cell + shape[1]
        ]
    return np.clip(128 + img + rng.normal(0, 2, img.shape), 5, 250).astype(np.uint8)


def _jpeg(img, q):
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_UNCHANGED)


def test_decoded_jpeg_is_compatible_and_its_quality_found():
    for q in (60, 85):
        c = JC.analyse(_jpeg(_natural(1), q))
        assert c.jpeg_history
        assert c.quality == q and c.quality_error < 0.5
        assert c.incompatible.sum() <= 1
        assert "Earlier JPEG compression found" in c.summary()


def test_edits_after_decoding_are_incompatible():
    dec = _jpeg(_natural(2), 80)
    out = dec.copy()
    out[100:228, 200:328] = cv.resize(_natural(9), (128, 128), interpolation=cv.INTER_AREA)  # pasted
    cv.putText(out, "X", (450, 400), cv.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    c = JC.analyse(out)
    m = JC.expand(c.incompatible, out.shape, c.origin)
    assert m[104:224, 204:324].mean() > 0.9
    far = np.ones(out.shape[:2], bool)
    far[90:240, 190:340] = False
    far[330:420, 430:520] = False
    assert m[far].sum() / 64 <= 2


def test_cropped_grid_and_grayscale():
    dec = _jpeg(_natural(3), 75)[3:, 5:]
    c = JC.analyse(dec)
    assert c.jpeg_history and c.origin == (5, 3) or c.origin == (8 - 3, 8 - 5)
    gray = _jpeg(cv.cvtColor(_natural(4), cv.COLOR_BGR2GRAY), 70)
    g = JC.analyse(gray)
    assert g.jpeg_history and g.quality == 70


def test_no_history_without_jpeg():
    assert not JC.analyse(_natural(5)).jpeg_history
    resized = cv.resize(_jpeg(_natural(6), 80), None, fx=0.75, fy=0.75, interpolation=cv.INTER_AREA)
    assert not JC.analyse(resized).jpeg_history
    assert not JC.analyse(np.zeros((5, 5, 3), np.uint8)).jpeg_history
