import os

import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.core import calibration as cal


def test_conformal_p():
    assert cal.conformal_p(5.0, [1, 2, 3, 4]) == pytest.approx(1 / 5)
    assert cal.conformal_p(0.0, [1, 2, 3, 4]) == pytest.approx(1.0)
    assert cal.conformal_p(2.0, [1, 2, 3, float("nan")]) == pytest.approx(3 / 4)


def test_conformal_p_is_valid_under_exchangeability():
    rng = np.random.default_rng(0)
    ps = []
    for _ in range(2000):
        x = rng.normal(size=20)
        ps.append(cal.conformal_p(x[0], x[1:]))
    ps = np.array(ps)
    for alpha in (0.05, 0.1, 0.25):
        assert np.mean(ps <= alpha) <= alpha + 0.02


def _folder(tmp_path, n=5, quality=90):
    rng = np.random.default_rng(1)
    for i in range(n):
        img = np.clip(128 + rng.normal(0, 10, (96, 128, 3)), 0, 255).astype(np.uint8)
        cv.imwrite(str(tmp_path / f"ref{i}.jpg"), img, [cv.IMWRITE_JPEG_QUALITY, quality])
    (tmp_path / "notes.txt").write_text("not an image")
    return str(tmp_path)


def test_score_references_uses_cache(tmp_path, monkeypatch):
    from gui.sherloq_app.bench import detectors

    folder = _folder(tmp_path)
    calls = []

    def fake(img):
        calls.append(1)
        return np.zeros(img.shape[:2]), float(img.mean())

    monkeypatch.setitem(detectors.DETECTORS, "fake", detectors.Detector("fake", "x", "x", fake))
    ref = cal.score_references(folder, ["fake"])
    assert ref.n == 5 and len(calls) == 5
    assert os.path.exists(os.path.join(folder, cal.CACHE_NAME))
    ref2 = cal.score_references(folder, ["fake"])
    assert len(calls) == 5  # all from cache
    assert ref2.scores == ref.scores
    assert all(i["jpeg_quality"] is not None for i in ref.info)


def test_calibrate_and_comparability(tmp_path, monkeypatch):
    from gui.sherloq_app.bench import detectors

    monkeypatch.setitem(
        detectors.DETECTORS, "fake", detectors.Detector("fake", "x", "x", lambda im: (None, float(im.mean())))
    )
    ref = cal.score_references(_folder(tmp_path), ["fake"])
    bright = np.full((96, 128, 3), 250, np.uint8)
    (res,) = cal.calibrate(bright, ref)
    assert res.p_value == pytest.approx(1 / 6) and res.n_reference == 5
    info = {"width": 128, "height": 96, "jpeg_quality": 90}
    warnings = cal.comparability(info, ref)
    assert len(warnings) == 1 and "Only 5 references" in warnings[0]
    warnings = cal.comparability({"width": 200, "height": 96, "jpeg_quality": None}, ref)
    assert any("Size" in w for w in warnings) and any("not a JPEG" in w for w in warnings)


def test_bonferroni():
    assert cal.bonferroni([0.01, 0.2]) == pytest.approx(0.02)
    assert cal.bonferroni([]) == 1.0


def test_combined_p_valid_and_powerful():
    rng = np.random.default_rng(3)
    clean_ps, forged_ps = [], []
    for _ in range(400):
        ref_scores = rng.normal(size=(3, 40))
        ref = cal.Reference("x", files=[""] * 40, scores={f"t{k}": list(ref_scores[k]) for k in range(3)})
        clean = {f"t{k}": float(rng.normal()) for k in range(3)}
        clean_ps.append(cal.combined_p(clean, ref))
        forged = dict(clean, t1=4.0)  # one tool fires
        forged_ps.append(cal.combined_p(forged, ref))
    clean_ps, forged_ps = np.array(clean_ps), np.array(forged_ps)
    assert np.mean(clean_ps <= 0.1) <= 0.13
    assert np.mean(forged_ps <= 0.1) > 0.9
    # Bonferroni with 3 tools and 40 references cannot go below 3/41
    assert min(forged_ps) < 3 / 41


def test_combined_p_breaks_ties_by_exceedance():
    rng = np.random.default_rng(4)
    scores = {f"t{k}": list(rng.normal(size=25)) for k in range(5)}
    ref = cal.Reference("x", files=[""] * 25, scores=scores)
    far = {f"t{k}": 0.0 for k in range(5)}
    far["t0"] = 50.0  # far beyond every reference on one tool
    assert cal.combined_p(far, ref) == pytest.approx(1 / 26)


def test_robust_z_handles_constant_rows():
    z = cal.robust_z(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))
    assert (z[0] == 0).all() and z[1, 2] > 0
