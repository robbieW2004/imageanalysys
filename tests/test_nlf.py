import cv2 as cv
import numpy as np

from gui.sherloq_app.core import nlf as N


def _scene(seed, shape=(768, 1024)):
    """Smooth content from dark to bright with signal dependent (shot plus read) noise."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 1, (shape[0] // 64, shape[1] // 64)).astype(np.float32)
    base = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    ramp = np.linspace(20, 230, shape[1], dtype=np.float32)[None, :]
    clean = np.clip(ramp + 25 * (base - 0.5), 5, 250)
    sigma = np.sqrt(0.02 * clean + 0.3)  # about 0.8 in the shadows, 2.2 in the highlights
    return clean, sigma, rng


def _render(clean, sigma, rng):
    noisy = clean + rng.normal(0, 1, clean.shape) * sigma
    return cv.cvtColor(np.clip(np.round(noisy), 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)


def test_brightness_dependent_noise_is_consistent():
    clean, sigma, rng = _scene(1)
    m = N.analyse(_render(clean, sigma, rng))
    assert m.usable
    assert m.noise[-1] > 1.8 * m.noise[0]  # the curve follows the shot noise
    assert not m.flags.any()
    # a raw level map would call the bright half noisier; the ratio does not
    ok = m.ok
    left, right = ok.copy(), ok.copy()
    left[:, m.ok.shape[1] // 2 :] = False
    right[:, : m.ok.shape[1] // 2] = False
    assert np.median(m.sigma[right]) > 1.3 * np.median(m.sigma[left])
    assert abs(np.nanmedian(m.ratio[:, -8:]) - np.nanmedian(m.ratio[:, :8])) < 0.2
    assert "No region departs" in m.summary()


def test_too_clean_and_too_noisy_regions_are_flagged():
    clean, sigma, rng = _scene(2)
    y0, y1 = 256, 512
    s = sigma.copy()
    s[y0:y1, 128:384] *= 0.25  # smoothed or generated
    s[y0:y1, 640:896] *= 3.0  # pasted from a noisier camera
    m = N.analyse(_render(clean, s, rng))
    b = N.BLOCK
    clean_box = m.flags[y0 // b + 1 : y1 // b - 1, 128 // b + 1 : 384 // b - 1]
    noisy_box = m.flags[y0 // b + 1 : y1 // b - 1, 640 // b + 1 : 896 // b - 1]
    assert (clean_box == -1).mean() > 0.6  # the rounding floor and content curvature cap how clean a block can look
    assert (noisy_box == 1).mean() > 0.8
    outside = m.flags.copy()
    outside[y0 // b - 2 : y1 // b + 2] = 0
    assert not outside.any()
    score = N.score_map(_render(clean, s, rng))
    assert score.shape == clean.shape
    assert score[y0 + 48 : y1 - 48, 176:336].mean() > 0.8 and score[:160].mean() < 0.3
    assert "Candidates" in m.summary()


def test_tiny_or_flat_images():
    m = N.analyse(np.zeros((40, 40, 3), np.uint8))
    assert not m.usable and "Too few" in m.summary()
    assert N.score_map(np.full((300, 300), 128, np.uint8)).max() == 0
