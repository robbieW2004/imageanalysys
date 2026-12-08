import cv2 as cv
import numpy as np

from gui.sherloq_app.core import spectrum as SP


def _natural(seed, shape=(512, 768)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 24, shape[1] // 24, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 12, img.shape).astype(np.float32), (0, 0), 0.7) + rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _generated(seed, shape=(512, 768)):
    """2x transposed convolution with an uneven kernel: a generator's checkerboard."""
    low = _natural(seed, (shape[0] // 2, shape[1] // 2)).astype(np.float32)
    up = np.zeros((shape[0], shape[1], 3), np.float32)
    up[0::2, 0::2] = low
    k = np.array([[0.30, 0.55, 0.25], [0.55, 1.0, 0.45], [0.25, 0.45, 0.20]], np.float32)
    return np.clip(cv.filter2D(up, -1, k * 4 / k.sum()), 0, 255).astype(np.uint8)


def test_camera_like_noise_has_no_peaks():
    img = _natural(1)
    assert SP.analyse(img).peaks == []
    jpeg = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 85])[1], 1)
    assert SP.analyse(jpeg).off_grid == []


def test_generator_upsampling_peaks_at_nyquist():
    s = SP.analyse(_generated(2))
    freqs = {(p.fx, p.fy) for p in s.peaks}
    assert (0.5, 0.5) in freqs and (0.0, 0.5) in freqs and (0.5, 0.0) in freqs
    assert all(p.on_grid for p in s.peaks)
    assert "no JPEG history explains them" in s.summary(jpeg_history=False)


def test_generated_fill_inside_a_photo_is_localized():
    img = _natural(4)
    fill = _generated(5)
    img[128:384, 256:512] = fill[128:384, 256:512]
    score = SP.score_map(img)
    inside = score[176:336, 304:464]
    outside = np.concatenate([score[:96].ravel(), score[416:].ravel()])
    assert np.median(inside) > 5 * max(np.median(outside), 0.1)
    assert score.shape == img.shape[:2]


def test_small_image_and_grid_frequencies():
    tiny = _natural(6, (100, 120))
    s = SP.analyse(tiny)
    assert s.tiles == 0 and "smaller than one" in s.summary()
    grid = SP.grid_frequencies()
    assert len(grid) == len(set(grid)) and (0.5, 0.5) in grid and (0.0, 0.0) not in grid
