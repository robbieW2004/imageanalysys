import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.bench import forge
from gui.sherloq_app.bench.metrics import pixel_auc
from gui.sherloq_app.core import illuminant as I


def _scene(seed=0, shape=(384, 384)):
    """Mostly neutral surfaces with shading and texture under white light."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(60, 200, (shape[0] // 24, shape[1] // 24, 1)).astype(np.float32)
    shade = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)[..., None]
    tint = cv.resize(rng.uniform(0.9, 1.1, (6, 6, 3)).astype(np.float32), (shape[1], shape[0]))
    tex = rng.normal(0, 12, shape + (1,)).astype(np.float32)
    return np.clip((shade + tex) * tint, 0, 255).astype(np.uint8)


def test_greyness_ignores_a_colour_cast():
    # exact up to the +1 inside the log; 8 bit rounding adds noise on top
    img = _scene().astype(np.float32)
    cast = img * np.array([0.8, 1.0, 1.2], np.float32)
    a, b = I.greyness(img), I.greyness(cast)
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.corrcoef(a[ok], b[ok])[0, 1] > 0.99


def test_global_estimate_follows_the_light():
    img = _scene(1)
    warm = np.clip(img.astype(np.float32) * np.array([0.8, 1.0, 1.2]), 0, 255).astype(np.uint8)  # BGR
    g0 = I.illuminant_map(img).global_rgb
    g1 = I.illuminant_map(warm).global_rgb
    assert g1[0] / g1[2] > 1.3 * g0[0] / g0[2]  # more red than blue


@pytest.mark.parametrize("method", ["grey", "edge"])
def test_relit_region_stands_out(method):
    img = _scene(2)
    out, mask, _ = forge.relight(img, np.random.default_rng(4))
    m = I.illuminant_map(out, method=method)
    score = np.kron(np.nan_to_num(I.neighbour_contrast(m)), np.ones((m.cell, m.cell)))
    full = np.zeros(mask.shape)
    full[: score.shape[0], : score.shape[1]] = score
    assert pixel_auc(full, mask) > 0.8


def test_score_map_and_renders_have_image_shape():
    img = _scene(3, (200, 260))
    assert I.score_map(img).shape == img.shape[:2]
    m = I.illuminant_map(img)
    assert I.colour_render(m, img.shape[:2]).shape == img.shape
    assert I.value_render(m.angle, m.cell, img.shape[:2]).shape == img.shape
    assert "Global light colour" in m.summary()


def test_gray_image_rejected():
    with pytest.raises(ValueError):
        I.illuminant_map(np.zeros((64, 64), np.uint8))
