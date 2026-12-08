import cv2 as cv
import numpy as np

from gui.sherloq_app.core.utility import by_rows


def test_by_rows_matches_the_whole_array_call():
    rng = np.random.default_rng(0)
    img = rng.random((1000, 37, 3), np.float32)
    m = rng.random((2, 4), np.float32)
    whole = cv.transform(img, m)
    np.testing.assert_array_equal(by_rows(lambda part: cv.transform(part, m), img, rows=64), whole)
    gray = by_rows(lambda part: cv.transform(part, m[:1, :3]), img, rows=100)
    assert gray.shape == (1000, 37)
    small = img[:10]
    np.testing.assert_array_equal(by_rows(lambda part: part * 2, small), small * 2)
