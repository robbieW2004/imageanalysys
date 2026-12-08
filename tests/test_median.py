import numpy as np
import pytest

from gui.sherloq_app.core import forensics as F


@pytest.mark.parametrize("windows, levels", [(1, 1), (4, 4)])
def test_batched_median_features_equal_per_block(windows, levels):
    rng = np.random.default_rng(0)
    blocks = rng.integers(0, 256, (6, 64, 64)).astype(np.uint8)
    blocks[1] = 128  # flat: the metrics' zero guards
    blocks[2] = 0
    blocks[3, :32] = 255
    blocks[4] = np.clip(np.add.outer(np.arange(64), np.arange(64)) * 2, 0, 255)
    single = np.array([F.median_features(b, windows, levels) for b in blocks])
    batch = F.median_features_blocks(blocks, windows, levels)
    np.testing.assert_allclose(batch, single, rtol=1e-12, atol=1e-12)


def test_median_probability_layout_and_cancel():
    xgb = pytest.importorskip("xgboost")
    from gui.sherloq_app.paths import model_path

    booster = xgb.Booster()
    try:
        booster.load_model(model_path("median_b64.json"))
    except xgb.core.XGBoostError:
        pytest.skip("median model not bundled")
    gray = np.random.default_rng(1).integers(0, 256, (200, 300)).astype(np.uint8)
    prob, var = F.median_probability(gray, booster)
    assert prob.shape == var.shape == (200 // 64 + 2, 300 // 64 + 2)
    assert np.isclose(var[0, 0], gray[:64, :64].var())
    assert F.median_probability(gray, booster, cancelled=lambda: True) is None
