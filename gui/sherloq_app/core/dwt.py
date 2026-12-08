"""2D wavelet transforms on all cores.

``pywt.dwt2`` and ``pywt.wavedec2`` run on one core: seconds for a 48 MP
photo. A 2D transform is a 1D transform along axis 0 and then along axis 1
(the inverse in the opposite order), and every column, or row, of a 1D pass
is independent; these functions run the passes over strips of columns or rows
in threads (PyWavelets releases the GIL) and return what PyWavelets returns,
in the same order of operations.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pywt

STRIP = 256  # rows or columns per task


def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=os.cpu_count() or 1)


def _pass(func, arrays, axis: int, pool) -> list[np.ndarray]:
    """``func(*parts)``, a 1D transform along axis 1 returning a tuple, over
    strips across ``axis``, put back together in preallocated outputs.

    A pass along axis 0 transforms transposed contiguous strips: PyWavelets
    is three times slower along a strided axis (the values are the same)."""
    across = 1 - axis
    n = next(a.shape[across] for a in arrays if a is not None)

    def run(i):
        sl = [slice(None), slice(None)]
        sl[across] = slice(i, i + STRIP)
        parts = [a[tuple(sl)] if a is not None else None for a in arrays]
        if axis == 0:
            parts = [np.ascontiguousarray(p.T) if p is not None else None for p in parts]
            return [r.T for r in func(*parts)]
        return list(func(*parts))

    first = run(0)
    if n <= STRIP:
        return [np.ascontiguousarray(r) for r in first]
    outs = []
    for r in first:
        shape = list(r.shape)
        shape[across] = n
        outs.append(np.empty(shape, r.dtype))

    def place(i, results):
        sl = [slice(None), slice(None)]
        sl[across] = slice(i, i + STRIP)
        for out, r in zip(outs, results):
            out[tuple(sl)] = r

    place(0, first)
    list(pool.map(lambda i: place(i, run(i)), range(STRIP, n, STRIP)))
    return outs


def _dwt(arrays, wavelet, mode, axis, pool, keep="ad"):
    def func(x):
        a, d = pywt.dwt(x, wavelet, mode, axis=1)
        return tuple(c for c, k in ((a, "a"), (d, "d")) if k in keep)

    return _pass(func, arrays, axis, pool)


def _idwt(a, d, wavelet, mode, axis, pool):
    if a is None and d is None:
        return None

    def func(lo, hi):
        return (pywt.idwt(lo, hi, wavelet, mode, axis=1),)

    return _pass(func, [a, d], axis, pool)[0]


def dwt2(data, wavelet, mode="symmetric", pool=None):
    """As ``pywt.dwt2``: (cA, (cH, cV, cD))."""
    own = pool is None
    pool = pool or _pool()
    try:
        x = np.asarray(data)
        lo, hi = _dwt([x], wavelet, mode, 0, pool)
        aa, ad = _dwt([lo], wavelet, mode, 1, pool)
        da, dd = _dwt([hi], wavelet, mode, 1, pool)
        return aa, (da, ad, dd)
    finally:
        if own:
            pool.shutdown()


def diagonal(data, wavelet, mode="symmetric"):
    """Only the diagonal detail cD of :func:`dwt2` (a third of the work)."""
    with _pool() as pool:
        (hi,) = _dwt([np.asarray(data)], wavelet, mode, 0, pool, keep="d")
        (dd,) = _dwt([hi], wavelet, mode, 1, pool, keep="d")
    return dd


def idwt2(coeffs, wavelet, mode="symmetric", pool=None):
    """As ``pywt.idwt2`` (detail entries may be None)."""
    own = pool is None
    pool = pool or _pool()
    try:
        aa, (da, ad, dd) = coeffs
        lo = _idwt(aa, ad, wavelet, mode, 1, pool)
        hi = _idwt(da, dd, wavelet, mode, 1, pool)
        return _idwt(lo, hi, wavelet, mode, 0, pool)
    finally:
        if own:
            pool.shutdown()


def wavedec2(data, wavelet, mode="symmetric", level=None):
    """As ``pywt.wavedec2``: [cAn, (cHn, cVn, cDn), ..., (cH1, cV1, cD1)]."""
    a = np.asarray(data)
    if level is None:
        level = pywt.dwtn_max_level(a.shape, wavelet)
    details = []
    with _pool() as pool:
        for _ in range(level):
            a, d = dwt2(a, wavelet, mode, pool)
            details.append(d)
    return [a, *reversed(details)]


def waverec2(coeffs, wavelet, mode="symmetric"):
    """As ``pywt.waverec2``, including its trimming of odd sized levels."""
    a, ds = coeffs[0], coeffs[1:]
    with _pool() as pool:
        for d in ds:
            d = tuple(np.asarray(c) if c is not None else None for c in d)
            shapes = [c.shape for c in d if c is not None]
            if a is not None and shapes:
                a = a[tuple(slice(None, -1 if la == ld + 1 else None) for la, ld in zip(a.shape, shapes[0]))]
            a = idwt2((a, d), wavelet, mode, pool)
    return a
