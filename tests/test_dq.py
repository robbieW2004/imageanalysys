import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.bench.forge import jpeg
from gui.sherloq_app.bench.metrics import pixel_auc
from gui.sherloq_app.core import dq
from gui.sherloq_app.core.jpeg import get_tables


def _photo(seed=0, shape=(512, 512)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 32, shape[1] // 32, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    return np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)


def test_counts_single_compression_is_flat():
    n = dq.counts(5, 5, 10)
    assert (n == 1).all()
    n = dq.counts(10, 3, 10)  # coarse then fine: gaps
    assert (n == 0).any()


@pytest.mark.parametrize("q", [50, 70, 90, 95])
def test_single_compression_not_detected(q):
    assert not dq.analyse(jpeg(_photo(), q), get_tables(q)[:, :, 0]).detected


def test_higher_first_quality_not_claimed():
    # 90 then 75: the coarse second step erases the first one; nothing to find
    assert not dq.analyse(jpeg(jpeg(_photo(1), 90), 75), get_tables(75)[:, :, 0]).detected


@pytest.mark.parametrize("q1,q2", [(60, 90), (50, 80), (75, 90), (30, 70)])
def test_double_compression_detected_with_first_quality(q1, q2):
    res = dq.analyse(jpeg(jpeg(_photo(1), q1), q2), get_tables(q2)[:, :, 0])
    assert res.detected
    assert abs(res.first_quality - q1) <= 2
    lo, hi = res.quality_range
    assert lo - 1 <= q1 <= hi + 1
    assert res.gain >= 0.75 * res.ceiling  # libjpeg tables: one table explains nearly all


def test_pasted_region_is_localized():
    img = _photo(2)
    mask = np.zeros(img.shape[:2], bool)
    mask[192:320, 256:384] = True  # block aligned
    forged = jpeg(img, 60)
    forged[mask] = img[mask]
    final = jpeg(forged, 90)
    res = dq.analyse(final, get_tables(90)[:, :, 0])
    assert res.detected
    assert pixel_auc(dq.expand(res.block_map, img.shape[:2]), mask) > 0.9
