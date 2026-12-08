import numpy as np
import pytest
import pywt

from gui.sherloq_app.core import dwt as D


def _planes(c):
    for p in c:
        yield from (p if isinstance(p, tuple) else (p,))


@pytest.mark.parametrize("shape", [(5, 7), (301, 517), (600, 3), (64, 700)])
@pytest.mark.parametrize("wavelet", ["db1", "db8", "sym5", "bior2.6"])
@pytest.mark.parametrize("mode", ["symmetric", "periodization"])
def test_parallel_transforms_equal_pywavelets(shape, wavelet, mode, monkeypatch):
    monkeypatch.setattr(D, "STRIP", 64)  # several strips even on small arrays
    x = np.random.default_rng(0).integers(0, 256, shape).astype(np.uint8)
    a, b = pywt.dwt2(x, wavelet, mode), D.dwt2(x, wavelet, mode)
    for p, q in zip(_planes([a[0], a[1]]), _planes([b[0], b[1]])):
        np.testing.assert_array_equal(p, q)
    np.testing.assert_array_equal(D.diagonal(x, wavelet, mode), a[1][2])
    ca, cb = pywt.wavedec2(x, wavelet, mode), D.wavedec2(x, wavelet, mode)
    assert len(ca) == len(cb)
    for p, q in zip(_planes(ca), _planes(cb)):
        np.testing.assert_array_equal(p, q)
    cut = [ca[0]] + [tuple(pywt.threshold(c, 0.3 * np.abs(c).max(), "soft") for c in d) for d in ca[1:]]
    if len(cut) > 2:
        cut[-1] = (None, cut[-1][1], None)
    np.testing.assert_array_equal(D.waverec2(cut, wavelet, mode), pywt.waverec2(cut, wavelet, mode))
