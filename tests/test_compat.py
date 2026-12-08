"""Behaviour that changed between OpenCV 4 and 5 or NumPy releases."""

import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import forensics
from gui.sherloq_app.core.utility import compute_hist


def test_compute_hist_is_flat_and_complete():
    img = np.random.default_rng(0).integers(0, 256, (40, 30), np.uint8)
    h = compute_hist(img)
    assert h.shape == (256,) and h.dtype.kind == "i" and h.sum() == img.size
    assert np.isclose(compute_hist(img, normalize=True).sum(), 1.0)


@pytest.mark.parametrize("name", ["BRISK", "ORB", "AKAZE", "SIFT"])
def test_feature_detectors_available(name):
    img = cv.resize(np.random.default_rng(1).integers(0, 256, (16, 16), np.uint8), (200, 200), interpolation=cv.INTER_NEAREST)
    kpts, desc = forensics.feature_detector(name).detectAndCompute(img, None)
    assert len(kpts) > 0 and desc is not None


def test_flat_histogram_comparison_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64, 3), np.uint8)
    b = cv.GaussianBlur(a, (3, 3), 0)
    args = ([0, 1, 2], None, [32, 32, 32], [0, 256] * 3)
    h1 = cv.calcHist([a], *args).reshape(-1, 1)
    h2 = cv.calcHist([b], *args).reshape(-1, 1)
    x, y = h1.ravel() - h1.mean(), h2.ravel() - h2.mean()
    expected = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())
    assert np.isclose(cv.compareHist(h1, h2, cv.HISTCMP_CORREL), expected, atol=1e-6)
    assert np.isclose(cv.compareHist(h1, h1, cv.HISTCMP_CORREL), 1.0)
