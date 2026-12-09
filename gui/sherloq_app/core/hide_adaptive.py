"""Content adaptive hiding: syndrome trellis codes with HILL costs.

Modern steganography does not choose where to write: it gives every pixel a
cost (low in noisy texture, high in smooth areas and along clean edges) and
lets a code find the cheapest set of changes that carries the message.

* Costs: HILL (B. Li, M. Wang, J. Huang, X. Li, "A new cost function for
  spatial image steganography", ICIP 2014): the residual of a 3 x 3 high
  pass filter, its local mean (3 x 3) inverted, then spread with a 15 x 15
  mean, so whole smooth regions stay expensive.
* Code: syndrome trellis codes (T. Filler, J. Judas, J. Fridrich,
  "Minimizing additive distortion in steganography using syndrome trellis
  codes", IEEE TIFS 6(3), 2011): the receiver reads the message as the
  syndrome H y of the stego LSBs y; the sender runs the Viterbi algorithm
  over a banded parity check matrix built from a small h x w submatrix to
  find the y with that syndrome of least total cost. The receiver needs no
  costs, only the password (which fixes the pixel order and the submatrix).
* Changes are plus or minus one at random (LSB matching), so the pairs of
  values the classic LSB attacks look at stay intact.

The submatrix, framing (a 32 bit length in its own code first) and password
expansion are Sherloq's own. Sherloq has no detector for this (LSB
Steganalysis targets LSB replacement): it is here to show where the
detectors stop.

No Qt dependency.
"""

from __future__ import annotations

import hashlib

import cv2 as cv
import numpy as np

H_CONSTRAINT = 7  # trellis height: 128 states
MAX_ELEMENTS = 600_000  # cover elements used (memory and time of the trellis)
HEADER_W = 64  # code rate of the length header
WET = 1e10  # cost of a pixel that must not change


def hill_costs(plane: np.ndarray) -> np.ndarray:
    x = plane.astype(np.float64)
    k = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float64)
    r = np.abs(cv.filter2D(x, -1, k, borderType=cv.BORDER_REFLECT))
    r = cv.blur(r, (3, 3), borderType=cv.BORDER_REFLECT)
    rho = 1.0 / (r + 1e-10)
    rho = cv.blur(rho, (15, 15), borderType=cv.BORDER_REFLECT)
    return np.minimum(rho, WET)


def _seed(password: str, what: bytes) -> np.random.Generator:
    d = hashlib.sha256(what + password.encode("utf-8")).digest()
    return np.random.default_rng(np.frombuffer(d, np.uint32))


def _submatrix(password: str, w: int, h: int = H_CONSTRAINT) -> np.ndarray:
    """w columns of h bits, each with the top and bottom bit set (as in the
    reference implementation, so every row and column is used)."""
    rng = _seed(password, b"STC%d" % w)
    cols = rng.integers(0, 1 << h, w, dtype=np.int64)
    return cols | 1 | (1 << (h - 1))


def stc_embed(x: np.ndarray, rho: np.ndarray, msg: np.ndarray, cols: np.ndarray, h: int = H_CONSTRAINT) -> np.ndarray:
    """Stego bits y (same length as cover bits x) with syndrome msg and least
    total cost sum(rho[y != x]). Uses len(msg) * len(cols) elements of x."""
    m = len(msg)
    w = len(cols)
    n = m * w
    if n > len(x):
        raise ValueError("the cover is too short for the code")
    S = 1 << h
    states = np.arange(S)
    wght = np.full(S, np.inf)
    wght[0] = 0.0
    path = np.zeros((n, S), bool)
    xb = x[:n].astype(np.int64)
    r = rho[:n]
    idx = 0
    for i in range(m):
        # the last h - 1 message bits see a truncated band
        mask = (1 << min(h, m - i)) - 1
        for j in range(w):
            c = int(cols[j]) & mask
            cost0 = r[idx] if xb[idx] else 0.0
            cost1 = 0.0 if xb[idx] else r[idx]
            w0 = wght + cost0
            w1 = wght[states ^ c] + cost1
            take1 = w1 < w0
            path[idx] = take1
            wght = np.where(take1, w1, w0)
            idx += 1
        # the lowest state bit is complete: it must equal the message bit
        wght = np.concatenate([wght[msg[i] :: 2], np.full(S // 2, np.inf)])
    if not np.isfinite(wght[0]):
        raise ValueError("no stego sequence carries this message (too many pixels may not change)")
    y = np.zeros(n, np.int64)
    state = 0
    idx = n - 1
    for i in range(m - 1, -1, -1):
        state = 2 * state + int(msg[i])
        mask = (1 << min(h, m - i)) - 1
        for j in range(w - 1, -1, -1):
            bit = int(path[idx, state])
            y[idx] = bit
            if bit:
                state ^= int(cols[j]) & mask
            idx -= 1
    out = x.astype(np.int64).copy()
    out[:n] = y
    return out


def stc_extract(y: np.ndarray, m: int, cols: np.ndarray, h: int = H_CONSTRAINT) -> np.ndarray:
    """The syndrome of the first m * len(cols) bits of y."""
    w = len(cols)
    n = m * w
    yy = np.asarray(y[:n], np.int64)
    ones = np.flatnonzero(yy)
    blk, j = ones // w, ones % w
    rows = []
    for t in range(h):
        hit = (cols[j] >> t) & 1
        r = blk[hit.astype(bool)] + t
        rows.append(r[r < m])
    allrows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    return (np.bincount(allrows, minlength=m)[:m] & 1).astype(np.int64)


def _planes(image: np.ndarray) -> list[np.ndarray]:
    img = np.asarray(image)
    if img.ndim == 2:
        return [img]
    return [img[:, :, k] for k in range(min(3, img.shape[2]))]


def _order(image: np.ndarray, password: str) -> np.ndarray:
    total = sum(p.size for p in _planes(image))
    return _seed(password, b"order").permutation(total)[:MAX_ELEMENTS]


def capacity(image: np.ndarray) -> int:
    """Bytes at a payload of half a bit per used element (safe for the code)."""
    n = min(sum(p.size for p in _planes(image)), MAX_ELEMENTS)
    return max(0, (n - 32 * HEADER_W) // 2 // 8)


def embed(image: np.ndarray, payload: bytes, password: str, rng: np.random.Generator | None = None) -> tuple[np.ndarray, int, float]:
    """Hide ``payload``; returns (stego image, pixels changed, bits per used element)."""
    img = np.asarray(image)
    planes = _planes(img)
    flat = np.concatenate([p.ravel() for p in planes]).astype(np.int64)
    rho = np.concatenate([hill_costs(p).ravel() for p in planes])
    order = _order(img, password)
    x = flat[order] & 1
    r = rho[order]
    bits = np.unpackbits(np.frombuffer(payload, np.uint8)).astype(np.int64)
    m = len(bits)
    head = np.unpackbits(np.frombuffer(m.to_bytes(4, "big"), np.uint8)).astype(np.int64)
    n_head = 32 * HEADER_W
    rest = len(order) - n_head
    if m == 0 or rest // m < 2:
        raise ValueError(f"the message needs {len(payload):,} bytes, this image holds about {capacity(img):,}")
    w = min(rest // m, 50)
    y = np.empty_like(x)
    y[:n_head] = stc_embed(x[:n_head], r[:n_head], head, _submatrix(password, HEADER_W))
    body = stc_embed(x[n_head:], r[n_head:], bits, _submatrix(password, w))
    y[n_head:] = body
    change = np.flatnonzero(y != x)
    rng = rng or np.random.default_rng()
    vals = flat[order[change]]
    step = np.where(rng.random(len(change)) < 0.5, -1, 1)
    step = np.where(vals == 0, 1, np.where(vals == 255, -1, step))
    flat[order[change]] = vals + step
    out = img.copy()
    pos = 0
    for k, p in enumerate(planes):
        part = flat[pos : pos + p.size].reshape(p.shape).astype(np.uint8)
        if img.ndim == 2:
            out = part
        else:
            out[:, :, k] = part
        pos += p.size
    return out, len(change), (m + 32) / (n_head + m * w)


def extract(image: np.ndarray, password: str) -> bytes | None:
    img = np.asarray(image)
    flat = np.concatenate([p.ravel() for p in _planes(img)]).astype(np.int64)
    order = _order(img, password)
    y = flat[order] & 1
    n_head = 32 * HEADER_W
    if len(y) < n_head:
        return None
    m = int.from_bytes(np.packbits(stc_extract(y[:n_head], 32, _submatrix(password, HEADER_W)).astype(np.uint8)).tobytes(), "big")
    rest = len(y) - n_head
    if m <= 0 or m % 8 or rest // m < 2:
        return None
    w = min(rest // m, 50)
    bits = stc_extract(y[n_head:], m, _submatrix(password, w))
    return np.packbits(bits.astype(np.uint8)).tobytes()
