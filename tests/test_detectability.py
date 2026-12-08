import numpy as np
import pytest

from gui.sherloq_app.bench import forge
from gui.sherloq_app.core import detectability as dt


def test_cell_means_and_expand():
    score = np.arange(36, dtype=float).reshape(6, 6)
    m = dt.cell_means(score, 3)
    assert m.shape == (2, 2)
    assert m[0, 0] == pytest.approx(score[:3, :3].mean())
    grid = np.array([[True, False], [False, False]])
    big = dt.expand(grid, 3, (7, 7))
    assert big[:3, :3].all() and big.sum() == 9


def test_lattice_covers_every_cell_once():
    total = np.zeros((7, 8), int)
    for dy in range(3):
        for dx in range(3):
            total += dt.lattice(7, 8, 3, dy, dx)
    assert (total == 1).all()


def test_rank_against_reference():
    r = dt.rank_against_reference(np.array([0.5, 10.0]), np.array([1.0, 2.0, 3.0]))
    assert list(r) == [0.0, 1.0]


def test_local_contrast_ignores_texture_borders():
    values = np.ones((6, 8))
    values[:, 4:] = 9.0  # two textures side by side
    assert np.allclose(dt.local_contrast(values), 0)
    values[2, 1] = 5.0
    assert dt.local_contrast(values)[2, 1] == pytest.approx(4.0)


def _two_textures(seed=0):
    """Left half smooth and quiet, right half strong random texture."""
    rng = np.random.default_rng(seed)
    img = np.full((256, 384, 3), 120, np.float32)
    img += rng.normal(0, 1.0, img.shape)
    img[:, 192:] += rng.normal(0, 25, (256, 192, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_noise_is_visible_in_smooth_area_and_hidden_in_texture():
    from gui.sherloq_app.bench.detectors import DETECTORS

    img = _two_textures()
    rank = dt.blind_spot_map(img, lambda im: DETECTORS["wavelet_noise"].run(im)[0], forge.edit_noise, cell=32, spacing=3)
    assert not np.isnan(rank).any()
    left, right = rank[:, : 192 // 32], rank[:, 192 // 32 :]
    assert (left > 0.95).mean() > 0.8
    assert (right > 0.95).mean() < 0.3


def test_blind_spots_and_combined():
    img = _two_textures(1)
    res = dt.blind_spots(img, ["wavelet_noise", "ela"], "noise", cell=32, spacing=3)
    assert [r.detector for r in res] == ["wavelet_noise", "ela"]
    assert 0 <= res[0].coverage() <= 1
    both = dt.combined(res)
    assert both.shape == res[0].rank.shape
    assert both.sum() >= res[0].detected(0.05 / 2).sum()


def test_too_small_image():
    with pytest.raises(ValueError):
        dt.blind_spot_map(np.zeros((64, 64, 3), np.uint8), lambda im: im[..., 0], forge.edit_noise, cell=64)
