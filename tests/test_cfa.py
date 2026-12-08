import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import cfa


def _scene(seed, shape=(512, 640)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 24, shape[1] // 24, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 25, img.shape).astype(np.float32), (0, 0), 1.2)
    return np.clip(img, 0, 255)


def _capture(scene, code, seed=0):
    """Sample a scene through a Bayer filter and demosaic it, as a camera does."""
    raw = np.zeros(scene.shape[:2], np.float32)
    raw[0::2, 0::2] = scene[0::2, 0::2, 0]
    raw[0::2, 1::2] = scene[0::2, 1::2, 1]
    raw[1::2, 0::2] = scene[1::2, 0::2, 1]
    raw[1::2, 1::2] = scene[1::2, 1::2, 2]
    raw += np.random.default_rng(seed).normal(0, 2, raw.shape)
    return cv.cvtColor(np.clip(raw, 0, 255).astype(np.uint8), code)


REGION = (slice(128, 320), slice(192, 448))


def _inside_outside(m, block=32):
    inside = np.zeros(m.prob.shape, bool)
    inside[REGION[0].start // block : REGION[0].stop // block, REGION[1].start // block : REGION[1].stop // block] = True
    flagged = m.prob > 0.5
    return flagged[inside].mean(), flagged[~inside & np.isfinite(m.prob)].mean()


# edge aware interpolation leaves a strong trace, VNG (closer to camera firmware) a weak one
@pytest.mark.parametrize("code, hit, false_alarm", [(cv.COLOR_BayerBG2BGR_EA, 0.8, 0.15), (cv.COLOR_BayerBG2BGR_VNG, 0.6, 0.25)])
def test_demosaiced_photo_has_traces_and_a_pasted_region_lacks_them(code, hit, false_alarm):
    photo = _capture(_scene(1), code)
    m = cfa.analyse(photo, 32)
    assert m.present and m.phase in (0, 1)
    donor = cv.resize(cv.resize(_capture(_scene(2), code), (500, 400), interpolation=cv.INTER_AREA), (640, 512))
    forged = photo.copy()
    forged[REGION] = donor[REGION]
    inside, outside = _inside_outside(cfa.analyse(forged, 32))
    assert inside > hit and outside < false_alarm


def test_region_pasted_at_an_odd_offset_is_on_the_other_lattice():
    code = cv.COLOR_BayerBG2BGR_EA
    photo = _capture(_scene(1), code)
    forged = photo.copy()
    forged[REGION] = np.roll(_capture(_scene(2), code), 1, axis=1)[REGION]
    m = cfa.analyse(forged, 32)
    inside, outside = _inside_outside(m)
    assert inside > 0.8 and outside < 0.15 and m.flipped.sum() >= 10


def test_compression_and_resizing_remove_the_traces():
    photo = _capture(_scene(1), cv.COLOR_BayerBG2BGR_EA)
    jpeg = cv.imdecode(cv.imencode(".jpg", photo, [cv.IMWRITE_JPEG_QUALITY, 85])[1], 1)
    assert not cfa.analyse(jpeg).present
    assert not cfa.analyse(cv.resize(photo, (480, 384), interpolation=cv.INTER_AREA)).present
    assert not cfa.score_map(jpeg).any()
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert np.isnan(cfa.analyse(flat).feature).all()
