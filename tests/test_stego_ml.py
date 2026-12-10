import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.bench import train_stego as T
from gui.sherloq_app.core import stego_ml as M


def _camera(seed, size=512):
    """Smooth scene, Bayer mosaic with sensor noise, demosaiced, JPEG 90."""
    rng = np.random.default_rng(seed)
    scene = cv.resize(rng.random((size // 16, size // 16, 3)).astype(np.float32), (size, size), interpolation=cv.INTER_CUBIC)
    scene = cv.GaussianBlur(scene, (0, 0), 2) * 200 + 25
    raw = np.zeros((size, size), np.float32)
    raw[0::2, 0::2] = scene[0::2, 0::2, 0]
    raw[0::2, 1::2] = scene[0::2, 1::2, 1]
    raw[1::2, 0::2] = scene[1::2, 0::2, 1]
    raw[1::2, 1::2] = scene[1::2, 1::2, 2]
    raw = np.clip(raw + rng.normal(0, 2.5, raw.shape), 0, 255).astype(np.uint8)
    rgb = cv.cvtColor(raw, cv.COLOR_BayerBG2BGR)
    return cv.imdecode(cv.imencode(".jpg", rgb, [cv.IMWRITE_JPEG_QUALITY, 90])[1], cv.IMREAD_COLOR)


def test_features_and_grid():
    img = _camera(0)
    f = M.color_features(img)
    assert f.shape == (875,)
    assert np.allclose(f.reshape(7, 125).sum(axis=1), 1)
    grid = M.tile_grid((3000, 4000, 3))
    assert len(grid) <= M.MAX_TILES and all(y + s <= 3000 and x + s <= 4000 for y, x, s in grid)
    assert M.tile_grid((300, 200, 3)) == [(50, 0, 200)]
    assert not M.is_color(cv.cvtColor(cv.cvtColor(img, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR))
    assert M.analyse(cv.cvtColor(img, cv.COLOR_BGR2GRAY), {}) == ([], [])


def test_ensemble_learns_lsb_matching_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    tiles = [_camera(s, 256) for s in range(60)]
    cover = np.array([M.color_features(t) for t in tiles])
    stego = np.array([M.color_features(T.lsb_matching(t, 0.4, rng)) for t in tiles])
    model = M.Ensemble.fit(cover[:40], stego[:40], learners=31, d_sub=100, rng=rng, meta={"threshold": 0.5})
    v0, v1 = model.votes(cover[40:]), model.votes(stego[40:])
    assert v1.mean() - v0.mean() > 0.5
    path = tmp_path / "m.npz"
    model.save(path)
    again = M.Ensemble.load(path)
    assert again.meta == {"threshold": 0.5}
    assert np.allclose(again.votes(stego[40:]), v1)
    assert np.allclose(again.score(stego[40:]), model.score(stego[40:]), atol=1e-4)


def test_hill_simulator_payload():
    img = _camera(3, 256)
    out = T.hill_simulator(img, 0.4, np.random.default_rng(0))
    d = out.astype(int) - img
    assert set(np.unique(d)) <= {-1, 0, 1}
    # ternary embedding changes fewer values than the payload in bits
    assert 0 < np.count_nonzero(d) < 0.4 * img.size


@pytest.mark.skipif(not M.load_models(), reason="no shipped models")
def test_shipped_models():
    models = M.load_models()
    assert set(models) == set(M.MODELS)
    for m in models.values():
        assert 0 < m.meta["threshold"] < 1 and "detection" in m.meta
    img = _camera(7, 768)
    stego = T.lsb_matching(img, 0.4, np.random.default_rng(0))
    clean_v, grid = M.analyse(img, models)
    stego_v, _ = M.analyse(stego, models)
    assert len(grid) == 9
    lsbm = {v.name: v for v in stego_v}["LSB matching"]
    assert lsbm.score > {v.name: v for v in clean_v}["LSB matching"].score
    assert lsbm.flagged


def test_widget():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from gui.sherloq_app.tools.stego.trained import TrainedStegoWidget, vote_overlay

    img = _camera(5, 512)
    w = TrainedStegoWidget("x.png", img)
    w.worker.wait()
    app.processEvents()
    assert w.summary.text() != "Scoring tiles..."
    grid = M.tile_grid(img.shape)
    assert vote_overlay(img, grid, np.linspace(0, 1, len(grid))).shape == img.shape
