import os
import cv2 as cv
import numpy as np

from gui.sherloq_app.bench.forge import jpeg
from gui.sherloq_app.core import hotpixels as H


def _scene(seed, shape=(240, 320)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(40, 200, (shape[0] // 16, shape[1] // 16, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def _camera(seed, n=25, shape=(240, 320)):
    rng = np.random.default_rng(100 + seed)
    return list(zip(rng.integers(2, shape[0] - 2, n), rng.integers(2, shape[1] - 2, n), rng.integers(0, 3, n)))


def _plant(img, cam, strength=100):
    out = img.astype(np.int32).copy()
    for y, x, c in cam:
        out[y, x, c] += strength
    return np.clip(out, 0, 255).astype(np.uint8)


def test_planted_defects_found_and_smooth_image_clean():
    img = _scene(0)
    assert len(H.find(img)) <= 2
    cam = _camera(0)
    found = {(d.y, d.x) for d in H.find(_plant(img, cam))}
    assert sum((y, x) in found for y, x, _ in cam) >= 0.9 * len(cam)


def test_repair_removes_defects():
    img = _scene(1)
    planted = _plant(img, _camera(1))
    fixed = H.repair(planted, H.find(planted))
    assert np.abs(fixed.astype(int) - img.astype(int)).max() < 20
    assert len(H.find(fixed)) <= 2


def test_same_camera_matches_other_camera_does_not():
    shape = (240, 320)
    a = H.find(jpeg(_plant(_scene(2), _camera(0)), 95))
    b = H.find(jpeg(_plant(_scene(3), _camera(0)), 95))
    c = H.find(jpeg(_plant(_scene(4), _camera(1)), 95))
    same = H.match(a, b, shape, tolerance=1)
    other = H.match(a, c, shape, tolerance=1)
    assert same.p_value < 1e-6 and len(same.shared) >= 5
    assert other.p_value > 0.01


def test_poisson_tail():
    assert H._poisson_sf(0, 3.0) == 1.0
    assert abs(H._poisson_sf(1, 2.0) - (1 - np.exp(-2.0))) < 1e-12
    assert H._poisson_sf(10, 0.01) < 1e-20 + 1e-15


def test_compare_folder_skips_other_sizes(tmp_path):
    shape = (240, 320)
    defects = H.find(_plant(_scene(5), _camera(0)))
    cv.imwrite(str(tmp_path / "same.png"), _plant(_scene(6), _camera(0)))
    cv.imwrite(str(tmp_path / "other.png"), _plant(_scene(7), _camera(1)))
    cv.imwrite(str(tmp_path / "small.png"), _scene(8, (100, 100)))
    res = H.compare_folder(defects, shape, str(tmp_path))
    assert [os.path.basename(p) for p, _ in res] == ["same.png", "other.png"]
    assert res[0][1].p_value < 1e-6


def test_prefilter_matches_full_search():
    """The morphology prefilter must not change what the exact test finds."""
    img = _plant(jpeg(_scene(3), 95), _camera(3), 60)
    img[50, 60] = 0  # a dead pixel too
    for min_delta, min_z in ((16, 2), (8, 1.0), (30, 3)):
        fast = H._outliers(img[..., 1].astype(np.float32), min_delta, min_z)
        med, spread = H._neighbour_stats(img[..., 1].astype(np.float32))
        delta = img[..., 1] - med
        z = np.abs(delta) / (spread + 2.0)
        ys, xs = np.nonzero((np.abs(delta) >= min_delta) & (z >= min_z))
        assert sorted(zip(fast[0].tolist(), fast[1].tolist())) == sorted(zip(ys.tolist(), xs.tolist()))
