import numpy as np
import pytest

from gui.sherloq_app.bench import forge
from gui.sherloq_app.core import region_test as rt


def _rect(shape, y, x, h, w):
    m = np.zeros(shape, bool)
    m[y : y + h, x : x + w] = True
    return m


def test_translation_means_match_direct_mean():
    rng = np.random.default_rng(0)
    score = rng.random((40, 50))
    mask = _rect((40, 50), 5, 7, 6, 9)
    mask[5, 7] = False  # non rectangular shape
    means, y0, x0 = rt.translation_means(score, mask)
    assert (y0, x0) == (5, 7)
    kernel = mask[5:11, 7:16]
    for y, x in [(0, 0), (5, 7), (30, 40), (12, 3)]:
        direct = score[y : y + 6, x : x + 9][kernel].mean()
        assert means[y, x] == pytest.approx(direct)


def test_hot_region_gets_small_p_and_random_region_does_not():
    rng = np.random.default_rng(1)
    score = rng.random((200, 200))
    hot = _rect(score.shape, 80, 90, 20, 20)
    score[hot] += 1.0
    assert rt.location_p_value(score, hot).p_value < 0.01
    cold = _rect(score.shape, 10, 10, 20, 20)
    assert rt.location_p_value(score, cold).p_value > 0.01


def test_p_values_roughly_uniform_on_noise():
    rng = np.random.default_rng(2)
    ps = []
    for i in range(200):
        score = rng.random((64, 64))
        y, x = rng.integers(0, 54, 2)
        ps.append(rt.location_p_value(score, _rect(score.shape, y, x, 10, 10)).p_value)
    ps = np.array(ps)
    assert 0.02 < np.mean(ps < 0.1) < 0.2  # nominal 0.1


def test_region_too_large_returns_none():
    score = np.ones((50, 50))
    res = rt.location_p_value(score, _rect(score.shape, 0, 0, 40, 40))
    assert res.p_value is None


def test_bonferroni():
    assert rt.bonferroni([0.01, 0.5, None]) == pytest.approx(0.02)
    assert rt.bonferroni([0.9, 0.8]) == 1.0
    assert rt.bonferroni([None]) is None


def test_polygon_mask():
    m = rt.polygon_mask((20, 20), [(2, 2), (10, 2), (10, 8), (2, 8)])
    assert m[5, 5] and not m[15, 15]
    assert m.sum() == 9 * 7


def test_region_test_detects_noise_splice_with_wavelet_tool():
    img = np.full((256, 256, 3), 128, np.uint8)
    rng = np.random.default_rng(3)
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    mask = _rect(img.shape[:2], 96, 96, 64, 64)
    noisy = np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    img[mask] = noisy[mask]
    results, maps = rt.region_test(img, mask, ["wavelet_noise", "ela"])
    by = {r.detector: r for r in results}
    assert by["wavelet_noise"].p_value < 0.01
    assert set(maps) == {"wavelet_noise", "ela"}


def test_failing_detector_is_reported(monkeypatch):
    from gui.sherloq_app.bench import detectors

    def boom(img):
        raise RuntimeError("nope")

    monkeypatch.setitem(detectors.DETECTORS, "boom", detectors.Detector("boom", "x", "x", boom))
    img = np.zeros((64, 64, 3), np.uint8)
    results, maps = rt.region_test(img, _rect((64, 64), 0, 0, 8, 8), ["boom"])
    assert results[0].p_value is None and "nope" in results[0].detector
    assert maps == {}
