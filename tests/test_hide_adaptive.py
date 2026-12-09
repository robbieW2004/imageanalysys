"""Content adaptive hiding: syndrome trellis codes and HILL costs."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import hide_adaptive as A


def _photo(seed=0, shape=(240, 320)):
    rng = np.random.default_rng(seed)
    base = cv.GaussianBlur(rng.random((shape[0] // 8, shape[1] // 8, 3)).astype(np.float32), (0, 0), 1.5)
    img = cv.resize(base, shape[::-1], interpolation=cv.INTER_CUBIC) * 200 + 25
    img[:, : shape[1] // 2] += rng.normal(0, 8, (shape[0], shape[1] // 2, 3))  # textured left half
    return np.clip(img, 0, 255).astype(np.uint8)


def test_stc_syndrome_and_efficiency():
    rng = np.random.default_rng(0)
    n, m = 4000, 400
    x = rng.integers(0, 2, n)
    msg = rng.integers(0, 2, m)
    cols = A._submatrix("k", n // m)
    y = A.stc_embed(x, np.ones(n), msg, cols)
    assert np.array_equal(A.stc_extract(y, m, cols), msg)
    # a rate 1/10 code needs far fewer changes than one per two message bits
    assert np.count_nonzero(y != x) < 0.3 * m


def test_stc_avoids_wet_elements():
    rng = np.random.default_rng(1)
    n, m = 3000, 300
    x = rng.integers(0, 2, n)
    rho = np.ones(n)
    rho[::2] = A.WET  # every other element must not change
    msg = rng.integers(0, 2, m)
    cols = A._submatrix("k", n // m)
    y = A.stc_embed(x, rho, msg, cols)
    assert np.array_equal(A.stc_extract(y, m, cols), msg)
    assert np.count_nonzero(y[::2] != x[::2]) == 0


def test_embed_extract_and_changes_go_to_texture():
    img = _photo(2)
    msg = bytes(np.random.default_rng(3).integers(0, 256, 2000, dtype=np.uint8))
    out, changed, rate = A.embed(img, msg, "pw", np.random.default_rng(4))
    assert A.extract(out, "pw") == msg
    assert A.extract(out, "wrong") != msg
    d = np.abs(out.astype(int) - img)
    assert d.max() == 1
    assert changed < 8 * len(msg) / 2
    w = img.shape[1] // 2
    assert d[:, :w].sum() > 3 * d[:, w:].sum()
