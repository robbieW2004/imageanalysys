"""Baseline JPEG at the level of the quantized DCT coefficients.

JPEG hiding tools (JSteg, F5, OutGuess) change the coefficients a file
stores, so they need the exact coefficients of a cover and a way to write
changed ones back without decoding to pixels and compressing again (which
would wash the message out). Neither OpenCV nor Pillow exposes them, so this
module reads and writes them itself:

* read(): baseline and extended sequential Huffman files (SOF0, SOF1), any
  sampling factors, restart intervals. Progressive and arithmetic coded
  files are refused (from_image() makes a cover out of their pixels).
* write(): a baseline JFIF file with the standard Huffman tables of the JPEG
  specification (Annex K.3), as libjpeg writes by default.
* from_image(): compress pixels to coefficients with the IJG tables of a
  quality, 4:2:0 or 4:4:4.

Coefficients are kept per component as (block rows, block columns, 8, 8)
in natural order, covering the component's MCU padded area.

No Qt dependency.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from gui.sherloq_app.core.encoder import STANDARD_HUFFMAN_BITS

ZIGZAG = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ]
)  # fmt: skip

# standard Huffman values, JPEG specification Annex K.3 (counts are in encoder.py)
_DC_VALUES = list(range(12))
_AC_LUMA_VALUES = bytes.fromhex(
    "01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738"
    "393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4"
    "a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa"
)
_AC_CHROMA_VALUES = bytes.fromhex(
    "000102031104052131061241510761711322328108144291a1b1c109233352f0156272d10a162434e125f11718191a262728292a35"
    "363738393a434445464748494a535455565758595a636465666768696a737475767778797a82838485868788898a92939495969798"
    "999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa"
)
STANDARD_TABLES = {
    (0, 0): (STANDARD_HUFFMAN_BITS[(0, 0)], _DC_VALUES),
    (0, 1): (STANDARD_HUFFMAN_BITS[(0, 1)], _DC_VALUES),
    (1, 0): (STANDARD_HUFFMAN_BITS[(1, 0)], list(_AC_LUMA_VALUES)),
    (1, 1): (STANDARD_HUFFMAN_BITS[(1, 1)], list(_AC_CHROMA_VALUES)),
}


class JpegCodecError(ValueError):
    pass


@dataclass
class Component:
    ident: int
    h: int  # sampling factors
    v: int
    tq: int  # quantization table
    coef: np.ndarray  # (block rows, block columns, 8, 8) int32, natural order
    td: int = 0  # Huffman tables of the scan (DC, AC)
    ta: int = 0


@dataclass
class Jpeg:
    width: int
    height: int
    components: list[Component]
    tables: dict[int, np.ndarray]  # quantization tables, natural order, (8, 8)
    app: list[bytes] = field(default_factory=list)  # APPn and COM segments kept verbatim (marker included)

    @property
    def luma(self) -> Component:
        return self.components[0]

    def visible_blocks(self, index: int = 0) -> tuple[int, int]:
        """Block rows and columns of a component lying fully inside the image."""
        c = self.components[index]
        hmax = max(x.h for x in self.components)
        vmax = max(x.v for x in self.components)
        cw = -(-self.width * c.h // hmax)
        ch = -(-self.height * c.v // vmax)
        return ch // 8, cw // 8


# reading ---------------------------------------------------------------------------


def _huff_lookup(bits, values) -> tuple[np.ndarray, np.ndarray]:
    """16 bit lookahead tables: symbol and code length for every 16 bit window."""
    sym = np.zeros(65536, np.int32)
    length = np.zeros(65536, np.int32)
    code = 0
    k = 0
    for n in range(1, 17):
        for _ in range(bits[n - 1]):
            lo = code << (16 - n)
            hi = (code + 1) << (16 - n)
            sym[lo:hi] = values[k]
            length[lo:hi] = n
            k += 1
            code += 1
        code <<= 1
    return sym, length


def _unstuff(data: bytes) -> bytes:
    return data.replace(b"\xff\x00", b"\xff")


def _windows(data: bytes) -> np.ndarray:
    """For every bit position, the next 16 bits (padded with ones)."""
    bits = np.unpackbits(np.frombuffer(data + b"\xff\xff\xff", np.uint8)).astype(np.uint32)
    n = len(bits) - 16
    w = np.zeros(n, np.uint32)
    for k in range(16):
        w |= bits[k : k + n] << (15 - k)
    return w


def _extend(v: int, s: int) -> int:
    return v - (1 << s) + 1 if v < (1 << (s - 1)) else v


def read(data: bytes) -> Jpeg:
    """Coefficients of a baseline or extended sequential Huffman JPEG."""
    if data[:2] != b"\xff\xd8":
        raise JpegCodecError("not a JPEG file")
    pos = 2
    tables: dict[int, np.ndarray] = {}
    huff: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    app: list[bytes] = []
    comps: list[Component] = []
    width = height = 0
    restart = 0
    while pos < len(data):
        if data[pos] != 0xFF:
            raise JpegCodecError(f"marker expected at byte {pos}")
        marker = data[pos + 1]
        if marker == 0xFF:
            pos += 1
            continue
        if marker == 0xD9:
            break
        length = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
        body = data[pos + 4 : pos + 2 + length]
        if 0xE0 <= marker <= 0xEF or marker == 0xFE:
            # the MPF index points at images stored after the end of this one,
            # which a rewritten file does not carry
            if not (marker == 0xE2 and body[:4] == b"MPF\x00"):
                app.append(data[pos : pos + 2 + length])
        elif marker == 0xDB:
            i = 0
            while i < len(body):
                pq, tq = body[i] >> 4, body[i] & 15
                n = 128 if pq else 64
                raw = body[i + 1 : i + 1 + n]
                vals = np.frombuffer(raw, ">u2" if pq else np.uint8).astype(np.int32)
                t = np.zeros(64, np.int32)
                t[ZIGZAG] = vals
                tables[tq] = t.reshape(8, 8)
                i += 1 + n
        elif marker == 0xC4:
            i = 0
            while i < len(body):
                tc, th = body[i] >> 4, body[i] & 15
                counts = list(body[i + 1 : i + 17])
                vals = list(body[i + 17 : i + 17 + sum(counts)])
                huff[(tc, th)] = _huff_lookup(counts, vals)
                i += 17 + sum(counts)
        elif marker in (0xC0, 0xC1):
            if body[0] != 8:
                raise JpegCodecError("only 8 bit samples are supported")
            height, width = struct.unpack(">HH", body[1:5])
            for k in range(body[5]):
                ident, hv, tq = body[6 + 3 * k : 9 + 3 * k]
                comps.append(Component(ident, hv >> 4, hv & 15, tq, np.zeros(0)))
        elif 0xC2 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            raise JpegCodecError("progressive, lossless or arithmetic coded JPEG: only sequential Huffman files are read")
        elif marker == 0xDD:
            restart = struct.unpack(">H", body[:2])[0]
        elif marker == 0xDA:
            if not comps or height == 0:
                raise JpegCodecError("scan before the frame header")
            ns = body[0]
            if ns != len(comps):
                raise JpegCodecError("non interleaved scans are not supported")
            for k in range(ns):
                cid, t = body[1 + 2 * k], body[2 + 2 * k]
                c = next(x for x in comps if x.ident == cid)
                c.td, c.ta = t >> 4, t & 15
            # entropy coded data runs to the next marker that is not RSTn or stuffing
            start = pos + 2 + length
            end = start
            while True:
                end = data.find(b"\xff", end)
                if end < 0 or end + 1 >= len(data):
                    end = len(data)
                    break
                nxt = data[end + 1]
                if nxt == 0 or 0xD0 <= nxt <= 0xD7:
                    end += 2
                    continue
                break
            _decode_scan(data[start:end], comps, huff, width, height, restart)
            pos = end
            continue
        pos += 2 + length
    if not comps or comps[0].coef.size == 0:
        raise JpegCodecError("no image data")
    return Jpeg(width, height, comps, tables, app)


def _decode_scan(scan: bytes, comps, huff, width, height, restart) -> None:
    hmax = max(c.h for c in comps)
    vmax = max(c.v for c in comps)
    mcux = -(-width // (8 * hmax))
    mcuy = -(-height // (8 * vmax))
    for c in comps:
        c.coef = np.zeros((mcuy * c.v, mcux * c.h, 8, 8), np.int32)
    total = mcux * mcuy
    # split at restart markers: each segment holds `restart` MCUs and starts afresh
    segments = []
    if restart:
        last = 0
        i = 0
        while True:
            i = scan.find(b"\xff", i)
            if i < 0 or i + 1 >= len(scan):
                break
            if 0xD0 <= scan[i + 1] <= 0xD7:
                segments.append(scan[last:i])
                last = i + 2
            i += 2
        segments.append(scan[last:])
    else:
        segments = [scan]
    flat = [c.coef.reshape(-1, 64) for c in comps]
    nbx = [c.coef.shape[1] for c in comps]
    zz = ZIGZAG.tolist()
    m = 0
    for seg in segments:
        if m >= total:
            break
        w = _windows(_unstuff(seg))
        wl = w
        nbits = len(w)
        pos = 0
        pred = [0] * len(comps)
        count = min(restart, total - m) if restart else total
        for _ in range(count):
            my, mx = divmod(m, mcux)
            for ci, c in enumerate(comps):
                dsym, dlen = huff[(0, c.td)]
                asym, alen = huff[(1, c.ta)]
                out = flat[ci]
                for by in range(c.v):
                    row = my * c.v + by
                    for bx in range(c.h):
                        if pos >= nbits:
                            raise JpegCodecError("entropy coded data ends early")
                        blk = out[row * nbx[ci] + mx * c.h + bx]
                        win = int(wl[pos])
                        s = int(dsym[win])
                        pos += int(dlen[win])
                        diff = 0
                        if s:
                            diff = _extend(int(wl[pos]) >> (16 - s), s)
                            pos += s
                        pred[ci] += diff
                        blk[0] = pred[ci]
                        k = 1
                        while k < 64:
                            win = int(wl[pos])
                            rs = int(asym[win])
                            pos += int(alen[win])
                            r, s = rs >> 4, rs & 15
                            if s == 0:
                                if r == 15:
                                    k += 16
                                    continue
                                break
                            k += r
                            if k > 63:
                                raise JpegCodecError("corrupt AC data")
                            blk[zz[k]] = _extend(int(wl[pos]) >> (16 - s), s)
                            pos += s
                            k += 1
            m += 1


# writing ---------------------------------------------------------------------------


def _huff_codes(bits, values) -> tuple[np.ndarray, np.ndarray]:
    codes = np.zeros(256, np.int64)
    lens = np.zeros(256, np.int64)
    code = 0
    k = 0
    for n in range(1, 17):
        for _ in range(bits[n - 1]):
            codes[values[k]] = code
            lens[values[k]] = n
            k += 1
            code += 1
        code <<= 1
    return codes, lens


def _size(v: np.ndarray) -> np.ndarray:
    a = np.abs(v).astype(np.int64)
    s = np.zeros(a.shape, np.int64)
    nz = a > 0
    s[nz] = np.floor(np.log2(a[nz])).astype(np.int64) + 1
    return s


def _bits(v: np.ndarray, s: np.ndarray) -> np.ndarray:
    v = v.astype(np.int64)
    return np.where(v < 0, v + (1 << s) - 1, v) & ((1 << s) - 1)


def _block_order(comps) -> list[np.ndarray]:
    """For every component, the stream position of each of its blocks (interleaved MCU order)."""
    mcux = comps[0].coef.shape[1] // comps[0].h
    per_mcu = sum(c.h * c.v for c in comps)
    out = []
    offset = 0
    for c in comps:
        rows, cols = c.coef.shape[:2]
        r, q = np.mgrid[0:rows, 0:cols]
        mcu = (r // c.v) * mcux + q // c.h
        within = offset + (r % c.v) * c.h + q % c.h
        out.append((mcu * per_mcu + within).ravel())
        offset += c.h * c.v
    return out


def _encode_scan(comps) -> bytes:
    dc_tab = {0: _huff_codes(*STANDARD_TABLES[(0, 0)]), 1: _huff_codes(*STANDARD_TABLES[(0, 1)])}
    ac_tab = {0: _huff_codes(*STANDARD_TABLES[(1, 0)]), 1: _huff_codes(*STANDARD_TABLES[(1, 1)])}
    orders = _block_order(comps)
    keys_b, keys_p, keys_j, codes, lens = [], [], [], [], []
    for ci, c in enumerate(comps):
        t = 0 if ci == 0 else 1
        order = orders[ci]
        zz = c.coef.reshape(-1, 64)[:, ZIGZAG].astype(np.int64)
        # DC differences follow the stream order of this component's blocks
        seq = np.argsort(order, kind="stable")
        dc = zz[seq, 0]
        diff = np.empty_like(dc)
        diff[seq] = np.diff(np.concatenate([[0], dc]))
        s = _size(diff)
        if s.max(initial=0) > 11:
            raise JpegCodecError("a DC difference is out of range")
        hc, hl = dc_tab[t]
        keys_b.append(order)
        keys_p.append(np.zeros(len(order), np.int64))
        keys_j.append(np.zeros(len(order), np.int64))
        codes.append((hc[s] << s) | _bits(diff, s))
        lens.append(hl[s] + s)
        # AC symbols
        ac = zz[:, 1:]
        b, p = np.nonzero(ac)
        p = p + 1  # position 1..63
        v = ac[b, p - 1]
        first = np.ones(len(b), bool)
        first[1:] = b[1:] != b[:-1]
        prev = np.where(first, 0, np.concatenate([[0], p[:-1]]))
        run = p - prev - 1
        nzrl = run // 16
        r = run % 16
        sz = _size(v)
        if sz.max(initial=0) > 10:
            raise JpegCodecError("an AC coefficient is out of range")
        ac_c, ac_l = ac_tab[t]
        sym = (r << 4) | sz
        keys_b.append(order[b])
        keys_p.append(p)
        keys_j.append(nzrl)
        codes.append((ac_c[sym] << sz) | _bits(v, sz))
        lens.append(ac_l[sym] + sz)
        if nzrl.any():
            idx = np.repeat(np.arange(len(b)), nzrl)
            j = np.arange(len(idx)) - np.repeat(np.cumsum(nzrl) - nzrl, nzrl)
            keys_b.append(order[b[idx]])
            keys_p.append(p[idx])
            keys_j.append(j)
            codes.append(np.full(len(idx), ac_c[0xF0]))
            lens.append(np.full(len(idx), ac_l[0xF0]))
        # end of block where the last coefficient is zero
        last = np.zeros(len(zz), np.int64)
        if len(b):
            ends = np.flatnonzero(np.concatenate([b[1:] != b[:-1], [True]]))
            last[b[ends]] = p[ends]
        eob = np.flatnonzero(last < 63)
        keys_b.append(order[eob])
        keys_p.append(np.full(len(eob), 64))
        keys_j.append(np.zeros(len(eob), np.int64))
        codes.append(np.full(len(eob), ac_c[0x00]))
        lens.append(np.full(len(eob), ac_l[0x00]))
    kb, kp, kj = (np.concatenate(x) for x in (keys_b, keys_p, keys_j))
    srt = np.lexsort((kj, kp, kb))
    code = np.concatenate(codes)[srt].astype(np.uint64)
    ln = np.concatenate(lens)[srt].astype(np.int64)
    # expand the codes to single bits in chunks (memory), carrying the bits
    # that do not fill a byte to the next chunk
    parts = []
    carry = np.zeros(0, np.uint8)
    step = 1 << 18
    for a in range(0, len(code), step):
        cc, ll = code[a : a + step], ln[a : a + step]
        total = int(ll.sum())
        rep = np.repeat(cc, ll)
        off = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(ll) - ll, ll)
        shift = (np.repeat(ll, ll) - 1 - off).astype(np.uint64)
        bits = np.concatenate([carry, ((rep >> shift) & np.uint64(1)).astype(np.uint8)])
        whole = len(bits) // 8 * 8
        parts.append(np.packbits(bits[:whole]))
        carry = bits[whole:]
    if len(carry):
        parts.append(np.packbits(np.concatenate([carry, np.ones(8 - len(carry), np.uint8)])))
    out = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
    ff = np.flatnonzero(out == 0xFF)
    return np.insert(out, ff + 1, 0).tobytes()


def _segment(marker: int, body: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


def write(jpeg: Jpeg) -> bytes:
    """A baseline JPEG file of the coefficients, with the standard Huffman tables."""
    comps = jpeg.components
    if len(comps) not in (1, 3):
        raise JpegCodecError("one or three components only")
    out = bytearray(b"\xff\xd8")
    jfif = [a for a in jpeg.app if a[1] == 0xE0 and a[4:9] == b"JFIF\x00"]
    if not jfif:
        out += _segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    for a in jpeg.app:
        out += a
    for tq, t in sorted(jpeg.tables.items()):
        if t.max() > 255:
            body = bytes([0x10 | tq]) + t.reshape(64)[ZIGZAG].astype(">u2").tobytes()
        else:
            body = bytes([tq]) + bytes(t.reshape(64)[ZIGZAG].astype(np.uint8).tolist())
        out += _segment(0xDB, body)
    sof = struct.pack(">BHHB", 8, jpeg.height, jpeg.width, len(comps))
    for c in comps:
        sof += bytes([c.ident, (c.h << 4) | c.v, c.tq])
    out += _segment(0xC0, sof)
    for (tc, th), (bits, vals) in sorted(STANDARD_TABLES.items()):
        if th == 1 and len(comps) == 1:
            continue
        out += _segment(0xC4, bytes([(tc << 4) | th]) + bytes(bits) + bytes(vals))
    sos = bytes([len(comps)])
    for i, c in enumerate(comps):
        t = 0 if i == 0 else 1
        sos += bytes([c.ident, (t << 4) | t])
    sos += b"\x00\x3f\x00"
    out += _segment(0xDA, sos)
    out += _encode_scan(comps)
    out += b"\xff\xd9"
    return bytes(out)


# from pixels -----------------------------------------------------------------------


def _dct(plane: np.ndarray) -> np.ndarray:
    h, w = plane.shape
    blocks = (plane.astype(np.float32) - 128).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    flat = np.ascontiguousarray(blocks.reshape(-1, 8))
    rows = cv.dct(flat, flags=cv.DCT_ROWS).reshape(-1, 8, 8)
    cols = cv.dct(np.ascontiguousarray(rows.transpose(0, 2, 1).reshape(-1, 8)), flags=cv.DCT_ROWS)
    return cols.reshape(h // 8, w // 8, 8, 8).transpose(0, 1, 3, 2)


def from_image(image: np.ndarray, quality: int = 90, subsampling: str = "4:2:0") -> Jpeg:
    """Quantized coefficients of BGR (or gray) pixels with the IJG tables of ``quality``."""
    from gui.sherloq_app.core.jpeg import get_tables

    img = np.asarray(image)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    t = get_tables(int(quality))
    tables = {0: t[:, :, 0].astype(np.int32), 1: t[:, :, 1].astype(np.int32)}
    h, w = img.shape[:2]
    if img.ndim == 2:
        planes = [img]
        factors = [(1, 1)]
    else:
        ycc = cv.cvtColor(np.ascontiguousarray(img), cv.COLOR_BGR2YCrCb)
        planes = [ycc[:, :, 0], ycc[:, :, 2], ycc[:, :, 1]]
        factors = [(2, 2), (1, 1), (1, 1)] if subsampling == "4:2:0" else [(1, 1)] * 3
    hmax = max(f[0] for f in factors)
    vmax = max(f[1] for f in factors)
    mh, mw = -(-h // (8 * vmax)) * 8 * vmax, -(-w // (8 * hmax)) * 8 * hmax
    comps = []
    for i, (p, (fh, fv)) in enumerate(zip(planes, factors)):
        p = cv.copyMakeBorder(p, 0, mh - h, 0, mw - w, cv.BORDER_REPLICATE).astype(np.float32)
        if (fh, fv) != (hmax, vmax):
            p = cv.resize(p, (mw * fh // hmax, mh * fv // vmax), interpolation=cv.INTER_AREA)
        tq = 0 if i == 0 else 1
        coef = np.rint(_dct(p) / tables[tq][None, None]).astype(np.int32)
        comps.append(Component(i + 1, fh, fv, tq, coef))
    if len(comps) == 1:
        tables = {0: tables[0]}
    return Jpeg(w, h, comps, tables)


def decode(data: bytes) -> np.ndarray | None:
    """Pixels of JPEG bytes (BGR), as libjpeg decodes them."""
    return cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)


def load_cover(data: bytes | None, image: np.ndarray, quality: int = 90) -> tuple[Jpeg, str]:
    """The cover's own coefficients when it is a sequential JPEG, else its
    pixels compressed at ``quality``; and a note saying which."""
    if data and data[:2] == b"\xff\xd8":
        try:
            j = read(data)
            if len(j.components) in (1, 3):
                return j, "the cover's own coefficients (no recompression)"
        except JpegCodecError as e:
            return from_image(image, quality), f"the cover was compressed again at quality {quality} ({e})"
    return from_image(image, quality), f"the pixels compressed at quality {quality}"
