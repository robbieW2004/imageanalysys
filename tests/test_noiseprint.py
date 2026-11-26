"""Regression tests for the PyTorch Noiseprint port.

tests/data/noiseprint_ref.npz holds a 64x64 gray crop and the outputs of the
original TensorFlow 1 implementation for QF 75 and 101.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gui.noiseprint import noiseprint  # noqa: E402

REF = os.path.join(os.path.dirname(__file__), "data", "noiseprint_ref.npz")


@pytest.mark.parametrize("qf", [75, 101])
def test_matches_tensorflow_reference(qf):
    ref = np.load(REF)
    out = noiseprint.genNoiseprint(ref["img"], qf)
    expected = ref[f"qf{qf}"]
    assert out.shape == expected.shape
    assert np.abs(out - expected).max() <= 1e-5 * np.abs(expected).max()


def test_all_quality_models_present_and_loadable():
    for qf in range(noiseprint.MIN_QF, noiseprint.MAX_QF + 1):
        assert os.path.exists(noiseprint.weights_file % ("net", qf)), qf
    net = noiseprint._load_net("net", 51)
    assert len(net.convs) == 17


def test_quality_is_clamped_and_large_images_are_tiled(monkeypatch):
    img = np.random.default_rng(0).uniform(0, 1, (96, 80)).astype(np.float32)
    low = noiseprint.genNoiseprint(img, 10)
    assert np.array_equal(low, noiseprint.genNoiseprint(img, 51))
    assert np.array_equal(
        noiseprint.genNoiseprint(img, 300), noiseprint.genNoiseprint(img, 101)
    )
    # force the tiled path on a small image and check it agrees away from tile seams
    monkeypatch.setattr(noiseprint, "largeLimit", 100)
    monkeypatch.setattr(noiseprint, "slide", 48)
    tiled = noiseprint.genNoiseprint(img, 90)
    monkeypatch.undo()
    whole = noiseprint.genNoiseprint(img, 90)
    assert tiled.shape == whole.shape
    assert np.abs(tiled - whole).max() < 1e-4 * np.abs(whole).max()
