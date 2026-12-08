import cv2 as cv
import numpy as np

from gui.sherloq_app.core import resampling as R


def _texture(shape=(120, 160), seed=0):
    rng = np.random.default_rng(seed)
    img = rng.uniform(0, 1, shape)
    return cv.GaussianBlur(img, (0, 0), 0.7)


def _reference(img, radius, a, sigma=0.005, d=0.1, max_iter=100, tol=0.01):
    """Straight transcription of the per pixel EM loop."""
    h, w = img.shape
    r = radius
    offs = [(dy, dx) for dy in range(2 * r + 1) for dx in range(2 * r + 1) if (dy, dx) != (r, r)]
    F = np.array([[img[y + dy - r, x + dx - r] for dy, dx in offs] for y in range(r, h - r) for x in range(r, w - r)])
    f = np.array([img[y, x] for y in range(r, h - r) for x in range(r, w - r)])
    s = sigma
    for _ in range(max_iter):
        res = f - F @ a
        g = np.exp(-(res**2) / s)
        wt = g / (g + d)
        s = (wt * res**2).sum() / wt.sum()
        a2 = np.linalg.inv(F.T * wt * wt @ F) @ F.T * wt * wt @ f
        if np.linalg.norm(a - a2) < 0.01:
            break
        a = a2
    return wt.reshape(h - 2 * r, w - 2 * r)


def test_matches_reference_loop():
    img = _texture((40, 50))
    for radius in (1, 2):
        k = (2 * radius + 1) ** 2 - 1
        a0 = np.random.default_rng(7).random(k)
        a0 /= a0.sum()
        ref = _reference(img, radius, a0.copy())
        fast = R.probability_map(img, radius, seed=7)
        assert fast.shape == ref.shape
        assert np.abs(fast - ref).max() < 1e-6


def test_upsampled_image_shows_periodic_peaks():
    img = _texture((200, 200))
    up = cv.resize(img, (300, 300), interpolation=cv.INTER_LINEAR)  # factor 1.5: period 3 pattern
    p_up = R.probability_map(up, 1, sample=20000)
    p_raw = R.probability_map(cv.resize(_texture((300, 300), 1), (300, 300)), 1, sample=20000)

    def peak(p):
        spec = np.abs(np.fft.fftshift(np.fft.fft2(p - p.mean())))
        spec *= R.high_pass(spec.shape)
        return spec.max() / np.median(spec)

    assert peak(p_up) > 3 * peak(p_raw)


def test_tiny_and_windows():
    assert R.probability_map(np.zeros((2, 2)), 1).shape == (0, 0)
    w = R.rotation_invariant_window((32, 32))
    assert w[16, 16] == 1 and w[0, 0] < 0.05
    h = R.high_pass((32, 32))
    assert h[16, 16] == 0 and h[0, 0] > 0.95
