"""Messages in the quantized DCT coefficients of a JPEG file, the way the
classic tools hide them, each with its own reader.

* JSteg (Derek Upham, 1993): the LSB of every luminance AC coefficient
  other than 0 and 1 is replaced, in block order, from the first block on.
* F5 (Andreas Westfeld, Information Hiding 2001): a password permutes the
  coefficients; nonzero AC coefficients carry one bit each (positive: the
  LSB, negative: its inverse), matrix encoding (1, 2^k - 1, k) hides k bits
  in each group of 2^k - 1 by changing at most one, and a change always
  lowers the magnitude. A coefficient that drops to 0 carries nothing (the
  reader skips zeros), so its bits are embedded again further on
  (shrinkage).
* OutGuess (Niels Provos, USENIX Security 2001): LSB replacement like JSteg
  but in coefficients chosen by a password, using at most the share of them
  that leaves enough unused coefficients to restore the histogram of every
  pair (2k, 2k + 1); the unused ones are then changed to undo the
  embedding's effect on the histogram.

The bit streams follow the published methods; the headers (a 4 byte length,
or the length and k for F5) and the password expansion are Sherloq's own, so
files made here are not readable by the original programs, and theirs not
by these readers. Only luminance is used, in blocks lying fully inside the
image, so JPEG Steganalysis sees exactly the coefficients that changed.

No Qt dependency.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

from gui.sherloq_app.core.jpeg_codec import ZIGZAG, Jpeg


def _rng(password: str, salt: bytes) -> np.random.Generator:
    seed = hashlib.sha256(salt + password.encode("utf-8")).digest()
    return np.random.default_rng(np.frombuffer(seed, np.uint32))


def _coef_view(jpeg: Jpeg) -> tuple[np.ndarray, np.ndarray]:
    """The luminance coefficients of the visible blocks as one flat array in
    block raster order and zigzag order inside the block (a copy), and the
    mask of AC positions."""
    rows, cols = jpeg.visible_blocks(0)
    c = jpeg.luma.coef[:rows, :cols].reshape(rows * cols, 64)[:, ZIGZAG]
    ac = np.ones((rows * cols, 64), bool)
    ac[:, 0] = False
    return c.reshape(-1).astype(np.int64), ac.reshape(-1)


def _put_back(jpeg: Jpeg, flat: np.ndarray) -> None:
    rows, cols = jpeg.visible_blocks(0)
    z = flat.reshape(rows * cols, 64)
    nat = np.empty_like(z)
    nat[:, ZIGZAG] = z
    jpeg.luma.coef[:rows, :cols] = nat.reshape(rows, cols, 8, 8).astype(np.int32)


def _to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, np.uint8)).astype(np.int64)


def _from_bits(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, np.uint8)).tobytes()


def _frame(payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + payload


# JSteg -------------------------------------------------------------------------------


def jsteg_capacity(jpeg: Jpeg) -> int:
    """Bytes JSteg can hide (after its 4 byte length)."""
    c, ac = _coef_view(jpeg)
    return max(0, int(np.count_nonzero(ac & (c != 0) & (c != 1))) // 8 - 4)


def jsteg_embed(jpeg: Jpeg, payload: bytes) -> int:
    """Hide in place; returns the number of coefficients changed."""
    c, ac = _coef_view(jpeg)
    pos = np.flatnonzero(ac & (c != 0) & (c != 1))
    bits = _to_bits(_frame(payload))
    if len(bits) > len(pos):
        raise ValueError(f"the message needs {len(bits) // 8:,} bytes, JSteg holds {len(pos) // 8:,} here")
    p = pos[: len(bits)]
    new = (c[p] & ~1) | bits
    changed = int(np.count_nonzero(new != c[p]))
    c[p] = new
    _put_back(jpeg, c)
    return changed


def jsteg_extract(jpeg: Jpeg) -> bytes | None:
    c, ac = _coef_view(jpeg)
    pos = np.flatnonzero(ac & (c != 0) & (c != 1))
    if len(pos) < 32:
        return None
    n = struct.unpack(">I", _from_bits(c[pos[:32]] & 1))[0]
    if 32 + 8 * n > len(pos):
        return None
    return _from_bits(c[pos[32 : 32 + 8 * n]] & 1)


# F5 ----------------------------------------------------------------------------------


def _f5_bit(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0, v & 1, 1 - (np.abs(v) & 1))


def _f5_order(jpeg: Jpeg, password: str) -> tuple[np.ndarray, np.ndarray]:
    c, ac = _coef_view(jpeg)
    order = _rng(password, b"F5").permutation(np.flatnonzero(ac))
    return c, order


def _f5_usable_bits(c: np.ndarray, order: np.ndarray) -> float:
    """Bits F5 can carry at k = 1: half the coefficients change, and a changed
    1 or -1 drops to 0 and carries nothing, with a margin for bad luck."""
    nz = c[order]
    nz = nz[nz != 0]
    ones = np.count_nonzero(np.abs(nz) == 1)
    return 0.9 * (len(nz) - ones / 2) - 64


def f5_capacity(jpeg: Jpeg) -> int:
    """Bytes F5 holds without matrix encoding (k = 1), after shrinkage."""
    c, order = _f5_order(jpeg, "")
    return max(0, int(_f5_usable_bits(c, order)) // 8)


def _f5_embed_stream(vals: list[int], start: int, bits: np.ndarray, k: int) -> tuple[int, int]:
    """Embed ``bits`` with matrix encoding (1, 2^k - 1, k) into the permuted
    coefficient values ``vals`` (a list, changed in place) from ``start``;
    returns the next position and the number of changes."""
    n = (1 << k) - 1
    i = start
    end = len(vals)
    changes = 0
    b = [int(x) for x in bits] + [0] * ((-len(bits)) % k)
    for gi in range(0, len(b), k):
        want = 0
        for x in b[gi : gi + k]:
            want = (want << 1) | x
        while True:
            # the next n nonzero coefficients
            idx = []
            j = i
            while len(idx) < n and j < end:
                if vals[j]:
                    idx.append(j)
                j += 1
            if len(idx) < n:
                raise ValueError("the message does not fit (F5 ran out of nonzero coefficients)")
            h = 0
            for t, p in enumerate(idx, start=1):
                v = vals[p]
                if (v & 1 if v > 0 else 1 - (-v & 1)):
                    h ^= t
            s = h ^ want
            if s == 0:
                i = j
                break
            p = idx[s - 1]
            vals[p] += -1 if vals[p] > 0 else 1
            changes += 1
            if vals[p]:
                i = j
                break
            # shrinkage: the group lost a coefficient, embed the same bits again
    return i, changes


def f5_embed(jpeg: Jpeg, payload: bytes, password: str) -> tuple[int, int]:
    """Hide in place; returns (k, coefficients changed)."""
    c, order = _f5_order(jpeg, password)
    need = 8 * len(payload)
    usable = _f5_usable_bits(c, order)
    k = 1
    while k < 7 and need * ((1 << (k + 1)) - 1) / (k + 1) <= usable:
        k += 1
    if need > usable:
        raise ValueError(f"the message needs {len(payload):,} bytes, F5 holds about {max(0, int(usable) // 8):,} here")
    vals = c[order].tolist()
    header = _to_bits(struct.pack(">I", (k << 24) | len(payload)))
    pos, ch1 = _f5_embed_stream(vals, 0, header, 1)
    _, ch2 = _f5_embed_stream(vals, pos, _to_bits(payload), k)
    c[order] = vals
    _put_back(jpeg, c)
    return k, ch1 + ch2


def f5_extract(jpeg: Jpeg, password: str) -> bytes | None:
    c, order = _f5_order(jpeg, password)
    vals = c[order]
    vals = vals[vals != 0]
    if len(vals) < 32:
        return None
    word = struct.unpack(">I", _from_bits(_f5_bit(vals[:32])))[0]
    k, n = word >> 24, word & 0xFFFFFF
    if not 1 <= k <= 7:
        return None
    m = (1 << k) - 1
    groups = -(-8 * n // k)
    if 32 + groups * m > len(vals):
        return None
    g = _f5_bit(vals[32 : 32 + groups * m]).reshape(groups, m)
    h = np.zeros(groups, np.int64)
    for t in range(m):
        h ^= g[:, t] * (t + 1)
    bits = ((h[:, None] >> np.arange(k - 1, -1, -1)[None]) & 1).reshape(-1)[: 8 * n]
    return _from_bits(bits)


# OutGuess ----------------------------------------------------------------------------


def _og_positions(jpeg: Jpeg, password: str) -> tuple[np.ndarray, np.ndarray]:
    c, ac = _coef_view(jpeg)
    usable = np.flatnonzero(ac & (c != 0) & (c != 1))
    return c, _rng(password, b"OutGuess").permutation(usable)


def outguess_capacity(jpeg: Jpeg) -> int:
    from gui.sherloq_app.core.stego_jpeg import outguess_capacity as share

    c, ac = _coef_view(jpeg)
    usable = c[ac & (c != 0) & (c != 1)]
    return max(0, int(share(usable) * len(usable)) // 8 - 4)


def outguess_embed(jpeg: Jpeg, payload: bytes, password: str) -> tuple[int, int]:
    """Hide in place; returns (coefficients changed by the message, by the corrections)."""
    c, pos = _og_positions(jpeg, password)
    bits = _to_bits(_frame(payload))
    cap = 8 * (outguess_capacity(jpeg) + 4)
    if len(bits) > cap:
        raise ValueError(f"the message needs {len(payload):,} bytes, OutGuess holds {cap // 8 - 4:,} here")
    emb, spare = pos[: len(bits)], pos[len(bits) :]
    old = c[emb].copy()
    new = (old & ~1) | bits
    c[emb] = new
    changed = new != old
    # every value the embedding added beyond what it removed is moved back to
    # its LSB partner in as many unused coefficients
    gained = dict(zip(*np.unique(new[changed], return_counts=True)))
    lost = dict(zip(*np.unique(old[changed], return_counts=True)))
    rng = _rng(password, b"OutGuess corrections")
    sv = c[spare]
    free = np.ones(len(sv), bool)
    fixes = 0
    for val, cnt in gained.items():
        d = int(cnt) - int(lost.get(val, 0))
        if d <= 0:
            continue
        cand = np.flatnonzero(free & (sv == val))
        pick = rng.choice(cand, min(d, len(cand)), replace=False) if len(cand) else []
        sv[pick] = int(val) ^ 1
        free[pick] = False
        fixes += len(pick)
    c[spare] = sv
    _put_back(jpeg, c)
    return int(np.count_nonzero(changed)), fixes


def outguess_extract(jpeg: Jpeg, password: str) -> bytes | None:
    c, pos = _og_positions(jpeg, password)
    if len(pos) < 32:
        return None
    n = struct.unpack(">I", _from_bits(c[pos[:32]] & 1))[0]
    if 32 + 8 * n > len(pos):
        return None
    return _from_bits(c[pos[32 : 32 + 8 * n]] & 1)


METHODS = ("JSteg", "F5", "OutGuess")


def embed(jpeg: Jpeg, method: str, payload: bytes, password: str = "") -> str:
    """Hide with one method in place and describe the changes."""
    if method == "JSteg":
        n = jsteg_embed(jpeg, payload)
        return f"JSteg: {n:,} coefficients changed, from the first block on."
    if method == "F5":
        k, n = f5_embed(jpeg, payload, password)
        return f"F5: matrix encoding with k = {k} (up to {k} bits per change), {n:,} coefficients shrunk."
    if method == "OutGuess":
        n, fixes = outguess_embed(jpeg, payload, password)
        return f"OutGuess: {n:,} coefficients changed by the message and {fixes:,} by the histogram corrections."
    raise ValueError(method)


def extract(jpeg: Jpeg, method: str, password: str = "") -> bytes | None:
    if method == "JSteg":
        return jsteg_extract(jpeg)
    if method == "F5":
        return f5_extract(jpeg, password)
    if method == "OutGuess":
        return outguess_extract(jpeg, password)
    raise ValueError(method)


def capacity(jpeg: Jpeg, method: str) -> int:
    return {"JSteg": jsteg_capacity, "F5": f5_capacity, "OutGuess": outguess_capacity}[method](jpeg)
