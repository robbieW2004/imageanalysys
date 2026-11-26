import os

import cv2
import numpy as np
import pytest

from gui.sherloq_app.core import prnu

SHAPE = (256, 320)


def _scene(rng, shape=SHAPE):
    """Smooth random content in the mid tones."""
    small = rng.uniform(60, 190, size=(shape[0] // 32, shape[1] // 32))
    return cv2.resize(small, shape[::-1], interpolation=cv2.INTER_CUBIC)


def _camera(seed, shape=SHAPE):
    return np.random.default_rng(seed).normal(0, 0.02, size=shape)


def _shot(rng, k):
    scene = _scene(rng, k.shape)
    img = scene * (1 + k) + rng.normal(0, 1.5, size=k.shape)
    return np.clip(img, 0, 255).astype(np.float32)


def _fingerprint(k, n, seed):
    rng = np.random.default_rng(seed)
    acc = prnu.FingerprintAccumulator()
    for _ in range(n):
        assert acc.add(_shot(rng, k))
    return acc.result()


def test_residual_shape_and_finite():
    rng = np.random.default_rng(0)
    for shape in [(256, 320), (101, 77)]:
        w = prnu.noise_residual(_scene(rng, shape))
        assert w.shape == shape
        assert np.isfinite(w).all()


def test_zero_mean_removes_row_and_column_means():
    x = np.random.default_rng(1).normal(size=(40, 50)) + np.arange(50)
    z = prnu.zero_mean(x)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(z.mean(axis=1), 0, atol=1e-9)


def test_identifies_correct_camera():
    ka, kb = _camera(10), _camera(20)
    fa, fb = _fingerprint(ka, 12, 100), _fingerprint(kb, 12, 200)
    query = _shot(np.random.default_rng(999), ka)
    pa, pb = prnu.match(query, fa), prnu.match(query, fb)
    assert pa > prnu.PCE_THRESHOLD
    assert pb < prnu.PCE_THRESHOLD
    assert pa > 10 * max(pb, 1)


def test_rotated_query_matches():
    ka = _camera(10)
    fa = _fingerprint(ka, 12, 100)
    query = np.rot90(_shot(np.random.default_rng(5), ka), 1)
    assert prnu.match(query, fa) > prnu.PCE_THRESHOLD


def test_size_mismatch_returns_none():
    fa = _fingerprint(_camera(10), 3, 100)
    assert prnu.match(np.zeros((100, 100), np.float32), fa) is None


def test_accumulator_rejects_other_shape():
    acc = prnu.FingerprintAccumulator()
    assert acc.add(np.full(SHAPE, 100, np.float32))
    assert not acc.add(np.full((SHAPE[0], SHAPE[1] + 1), 100, np.float32))
    assert acc.count == 1


def test_pce_shape_mismatch_raises():
    with pytest.raises(ValueError):
        prnu.pce(np.zeros((4, 4)), np.zeros((4, 5)))


def test_parse_camera_label():
    assert prnu.parse_camera_label("Canon_EOS_0001.jpg") == "Canon_EOS"
    assert prnu.parse_camera_label("Nikon_0001.jpg") == "Nikon_0001"


def test_scan_dataset_and_hash(tmp_path):
    for name in ["Cam_A_1.jpg", "Cam_A_2.JPG", "Cam_B_1.png", "notes.txt"]:
        (tmp_path / name).write_bytes(b"x")
    found = prnu.scan_dataset(str(tmp_path))
    assert list(found) == ["Cam_A"]
    h1 = prnu.folder_hash(found["Cam_A"])
    (tmp_path / "Cam_A_2.JPG").write_bytes(b"xy")
    assert prnu.folder_hash(found["Cam_A"]) != h1


def _spliced(seed=7):
    """Camera A shot with a 96x96 block pasted from a camera B shot."""
    ka, kb = _camera(10), _camera(20)
    rng = np.random.default_rng(seed)
    img = _shot(rng, ka)
    donor = _shot(rng, kb)
    img[80:176, 120:216] = donor[80:176, 120:216]
    return img


def test_localization_flags_pasted_block():
    fa = _fingerprint(_camera(10), 12, 100)
    rho, reliable, score = prnu.localization_map(_spliced(), fa, window=32)
    assert rho.shape == SHAPE and reliable.all()
    assert score > prnu.PCE_THRESHOLD
    inside = rho[100:156, 140:196].mean()
    outside = np.concatenate([rho[:60].ravel(), rho[200:].ravel()]).mean()
    assert inside < 0.3 * outside
    t = prnu.tamper_score(rho, reliable)
    assert t[100:156, 140:196].mean() > 0.6
    assert t[:60].mean() < 0.3


def test_localization_rotated_and_mismatch():
    fa = _fingerprint(_camera(10), 12, 100)
    rot = np.rot90(_spliced(), 1)
    rho, _, score = prnu.localization_map(rot, fa, window=32)
    assert rho.shape == rot.shape and score > prnu.PCE_THRESHOLD
    assert prnu.localization_map(np.zeros((50, 50), np.float32), fa) is None


def test_localization_marks_saturated_unreliable():
    fa = _fingerprint(_camera(10), 12, 100)
    img = _shot(np.random.default_rng(3), _camera(10))
    img[:, :100] = 255
    _, reliable, _ = prnu.localization_map(img, fa, window=32)
    assert not reliable[:, :60].any()
    assert reliable[:, 200:].all()
