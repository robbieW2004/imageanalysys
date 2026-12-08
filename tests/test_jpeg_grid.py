import cv2 as cv
import numpy as np

from gui.sherloq_app.core import jpeg_grid as JG


def _natural(seed, shape=(512, 640)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(30, 225, (shape[0] // 16, shape[1] // 16, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 8, img.shape).astype(np.float32), (0, 0), 0.8) + rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jpeg(img, q):
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)


def test_grid_found_and_crop_measured():
    img = _natural(1)
    assert not JG.analyse(img).present
    for q in (60, 90):
        g = JG.analyse(_jpeg(img, q))
        assert g.present and g.origin == (0, 0) and g.share > 0.5
        assert not (g.foreign >= 0).any()
    g = JG.analyse(_jpeg(img, 85)[3:, 5:])
    assert g.origin == (5, 3)
    assert "3 row(s) and 5 column(s)" in g.summary()
    assert not JG.analyse(cv.resize(_jpeg(img, 85), None, fx=0.9, fy=0.9)).present


def test_pasted_regions_are_localized():
    base = _jpeg(_natural(2), 85)
    donor = _jpeg(_natural(3), 85)
    y0, y1, x0, x1 = 128, 384, 192, 448
    inside = np.zeros(base.shape[:2], bool)
    inside[y0 + 32 : y1 - 32, x0 + 32 : x1 - 32] = True
    outside = np.ones(base.shape[:2], bool)
    outside[y0 - 64 : y1 + 64, x0 - 64 : x1 + 64] = False

    shifted = base.copy()
    shifted[y0:y1, x0:x1] = donor[y0 + 3 : y1 + 3, x0 + 5 : x1 + 5]  # another JPEG, 3 and 5 pixels off the grid
    g = JG.analyse(shifted)
    assert (g.foreign >= 0).any()
    assert set(np.unique(g.foreign[g.foreign >= 0])) == {(8 - 3) % 8 * 8 + (8 - 5) % 8}
    score = JG.score_map(shifted)
    assert score[inside].mean() > 0.8 and score[outside].mean() < 0.1

    lossless = base.copy()
    lossless[y0:y1, x0:x1] = _natural(4)[y0:y1, x0:x1]  # never compressed
    score = JG.score_map(lossless)
    assert score[inside].mean() > 0.8 and score[outside].mean() < 0.1
