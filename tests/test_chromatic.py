import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import chromatic as C


def _scene(seed, shape=(512, 768)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 16, shape[1] // 16)).astype(np.float32)
    gray = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_NEAREST)
    gray = cv.GaussianBlur(gray, (0, 0), 1.0) + rng.normal(0, 4, shape).astype(np.float32)
    tint = cv.resize(rng.uniform(0.85, 1.15, (4, 5, 3)).astype(np.float32), (shape[1], shape[0]))
    return np.clip(gray[..., None] * tint, 0, 255).astype(np.float32)


def _lens(img, alpha_r=1.003, alpha_b=0.997, centre=None):
    """Red magnified and blue shrunk about the optical centre, as a real lens does."""
    h, w = img.shape[:2]
    cx, cy = centre if centre else (w / 2, h / 2)
    out = img.copy()
    for c, a in ((2, alpha_r), (0, alpha_b)):
        m = np.array([[a, 0, (1 - a) * cx], [0, a, (1 - a) * cy]], np.float32)
        out[..., c] = cv.warpAffine(img[..., c], m, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT)
    return np.clip(out + np.random.default_rng(9).normal(0, 1, out.shape), 0, 255).astype(np.uint8)


def test_lens_model_is_recovered():
    m = C.analyse(_lens(_scene(1), centre=(300, 200)), 64)
    assert m.measurable
    red, blue = m.models["red"], m.models["blue"]
    assert red.k == pytest.approx(1 / 1.003 - 1, rel=0.1) and blue.k == pytest.approx(1 / 0.997 - 1, rel=0.1)
    assert abs(red.cx - 300) < 15 and abs(red.cy - 200) < 15
    assert np.nanmax(m.z) < 6


@pytest.mark.parametrize("quality", [None, 85])
def test_spliced_region_departs_from_the_model(quality):
    img = _lens(_scene(1))
    donor = _lens(_scene(2), 1.004, 0.996, centre=(100, 80))
    forged = img.copy()
    forged[64:256, 448:704] = donor[64:256, 448:704]
    if quality:
        forged = cv.imdecode(cv.imencode(".jpg", forged, [cv.IMWRITE_JPEG_QUALITY, quality])[1], 1)
    m = C.analyse(forged, 64)
    inside = np.zeros(m.z.shape, bool)
    inside[1:4, 7:11] = True
    assert np.nanmean(m.z[inside] > 4) > 0.8
    assert np.nanmean(m.z[~inside] > 4) < 0.05
    assert C.score_map(forged, 64)[100:200, 500:650].min() > 4


def test_no_aberration_is_reported_as_unmeasurable():
    plain = np.clip(_scene(3), 0, 255).astype(np.uint8)
    m = C.analyse(plain, 64)
    assert not m.measurable
    assert not C.score_map(plain, 64).any()
    assert C.render_vectors(plain, m).shape == plain.shape
