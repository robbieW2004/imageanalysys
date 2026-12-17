"""Copy-Move keypoint matching: chunked radius matching equals one call."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import forensics


def _pairs(matches):
    return [(m.queryIdx, m.trainIdx, m.distance) for m in matches]


def test_chunked_matching_equals_single_call(monkeypatch):
    rng = np.random.default_rng(0)
    # 600 descriptors with planted near duplicates, so there are matches to find
    desc = rng.integers(0, 256, (600, 64), dtype=np.uint8)
    desc[300:400] = desc[:100] ^ (rng.random((100, 64)) < 0.02).astype(np.uint8)
    radius = 0.2 * 255
    found = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True).radiusMatch(desc, desc, radius)
    expected = [m for sub in found for m in sub if m.queryIdx != m.trainIdx]
    assert len(expected) >= 100
    monkeypatch.setattr(forensics, "MATCH_CHUNK", 128)
    assert _pairs(forensics.match_keypoints(desc, radius)) == _pairs(expected)
    assert forensics.match_keypoints(None, radius) == []
