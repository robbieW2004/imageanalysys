import cv2 as cv
import numpy as np

from gui.sherloq_app.core import copymove as CM


def _natural(seed, shape=(600, 800)):
    """Textured scene: noise smoothed at several scales plus a little sensor noise."""
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.float32)
    for cell, amp in ((64, 60), (16, 35), (4, 20)):
        small = rng.uniform(-1, 1, (shape[0] // cell + 2, shape[1] // cell + 2)).astype(np.float32)
        img += amp * cv.resize(small, (shape[1] + 2 * cell, shape[0] + 2 * cell), interpolation=cv.INTER_CUBIC)[
            cell : cell + shape[0], cell : cell + shape[1]
        ]
    img = np.clip(128 + img + rng.normal(0, 2, shape), 0, 255).astype(np.uint8)
    return cv.cvtColor(img, cv.COLOR_GRAY2BGR)


def _jpeg(img, q=90):
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_COLOR)


def _clone(img, src, dst, size, angle=0.0):
    (y0, x0), (y1, x1) = src, dst
    c0 = (x0 + size / 2, y0 + size / 2)
    m = cv.getRotationMatrix2D(c0, angle, 1.0)
    m[0, 2] += x1 - x0
    m[1, 2] += y1 - y0
    warped = cv.warpAffine(img, m, (img.shape[1], img.shape[0]))
    out = img.copy()
    out[y1 : y1 + size, x1 : x1 + size] = warped[y1 : y1 + size, x1 : x1 + size]
    gt = np.zeros(img.shape[:2], bool)
    gt[y1 : y1 + size, x1 : x1 + size] = True
    source = np.zeros_like(gt)
    source[y0 : y0 + size, x0 : x0 + size] = True
    return out, gt, source


def test_clean_image_has_no_clone():
    cm = CM.analyse(_jpeg(_natural(1)))
    assert not cm.detected
    assert cm.mask().mean() < 0.001
    assert "No copied regions" in cm.summary()


def test_translated_clone_and_source_are_found_and_paired():
    fake, gt, source = _clone(_natural(2), (80, 100), (330, 520), 110)
    cm = CM.analyse(_jpeg(fake))
    m = cm.mask()
    assert m[gt].mean() > 0.6
    assert m[source].mean() > 0.6
    assert (m & ~cv.dilate((gt | source).astype(np.uint8), np.ones((30, 30))).astype(bool)).mean() < 0.002
    pair = max(cm.pairs, key=lambda p: p.area)
    assert pair.partner != pair.region
    dy, dx = pair.shift
    assert abs(abs(dy) - 250) < 4 and abs(abs(dx) - 420) < 4
    assert abs(pair.angle) < 3 and abs(pair.scale - 1) < 0.03


def test_rotated_clone_is_found():
    for angle in (90, 25):
        fake, gt, source = _clone(_natural(3), (90, 90), (340, 500), 120, angle)
        cm = CM.analyse(_jpeg(fake))
        m = cm.mask()
        assert m[gt].mean() > 0.4, angle
        pair = max(cm.pairs, key=lambda p: p.area)
        assert abs(abs(pair.angle) - angle) < 5, (angle, pair.angle)


def test_flat_tiny_and_large_images():
    flat = np.full((300, 400, 3), 120, np.uint8)
    assert not CM.analyse(flat).detected
    assert not CM.analyse(np.zeros((20, 30, 3), np.uint8)).detected
    big = cv.resize(_natural(4), (1800, 1350))
    cm = CM.analyse(big, work_pixels=500_000)
    assert cm.factor < 1
    assert cm.mask().shape == big.shape[:2]
