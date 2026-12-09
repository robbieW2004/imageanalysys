import cv2 as cv
import numpy as np

from gui.sherloq_app.bench import detectors, forge
from gui.sherloq_app.core import blur as B


def shapes(size=512, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 60, np.uint8)
    for _ in range(size // 8):
        x, y = rng.integers(0, size - 32, 2)
        w, h = rng.integers(10, 60, 2)
        cv.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(100, 230)), -1)
    return img


def test_blur_width_matches_the_gaussian():
    img = shapes().astype(np.float32)
    for s in (1.0, 2.0, 3.0):
        b = np.clip(cv.GaussianBlur(img, (0, 0), s), 0, 255).astype(np.uint8)
        _, _, sig, over = B.edge_measurements(b)
        assert len(sig) > 1000
        assert abs(np.median(sig) - s) < 0.2 * s
        assert np.median(over) < 0.01


def test_sharpening_raises_the_rims():
    b = cv.GaussianBlur(shapes().astype(np.float32), (0, 0), 1.0)
    rims = []
    for amount in (0.0, 1.0, 2.0):
        sh = np.clip(b + amount * (b - cv.GaussianBlur(b, (0, 0), 1.5)), 0, 255).astype(np.uint8)
        rims.append(np.median(B.edge_measurements(sh)[3]))
    assert rims[0] < 0.01 < rims[1] < rims[2]


def test_blurred_region_stands_out():
    img = cv.cvtColor(cv.GaussianBlur(shapes(768, 1), (0, 0), 0.7), cv.COLOR_GRAY2BGR)
    out = img.copy()
    out[256:512, 256:512] = cv.GaussianBlur(img, (0, 0), 2.5)[256:512, 256:512]
    r = B.analyse(out)
    inside = r.blur_z[9:15, 9:15]
    outside = np.concatenate([r.blur_z[:6].ravel(), r.blur_z[-6:].ravel()])
    assert np.median(inside) > 3 * max(np.median(outside), 0.3)
    assert r.global_sigma < 1.5 and "cells" in r.summary()


def test_many_edges_and_flat_images():
    big = np.tile(shapes(512, 2), (2, 4))  # more than 32767 edge pixels in one remap
    ys, xs, sig, over = B.edge_measurements(big)
    assert len(sig) > 33000
    flat = B.analyse(np.full((200, 300, 3), 128, np.uint8))
    assert not np.isfinite(flat.sigma).any() and "Too few edges" in flat.summary()


def test_benchmark_edits_and_detectors():
    rng = np.random.default_rng(0)
    img = cv.cvtColor(shapes(256), cv.COLOR_GRAY2BGR)
    for op in (forge.blur, forge.sharpen):
        out, mask, params = op(img, rng)
        assert mask.any() and not np.array_equal(out, img) and params
        assert np.array_equal(out[~mask], img[~mask])
    for name in ("blur", "sharpen"):
        score, s = detectors.DETECTORS[name].run(img)
        assert score.shape == img.shape[:2] and np.isfinite(s)
