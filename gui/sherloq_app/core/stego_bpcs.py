"""Steganalysis of bit plane complexity segmentation (BPCS) embedding.

BPCS (E. Kawaguchi and R. O. Eason) hides data in every bit plane, not only
the lowest: each plane (usually in canonical Gray code) is cut into 8 x 8
blocks, and every block whose complexity (the number of changes between
neighbouring bits, over the 112 possible) reaches a threshold alpha0 (about
0.3) counts as noise and is replaced by 64 message bits. A message block that
is itself too simple is conjugated (XOR with a checkerboard, complexity 1 -
alpha) and the conjugation is recorded, so every block written has
complexity alpha0 or more.

Natural bit planes have a smooth complexity distribution across alpha0.
Random message blocks have complexity close to 0.5 (binomial, standard
deviation about 0.047), so the blocks just above alpha0 are all replaced and
the histogram drops to almost nothing right at the threshold. For every
channel, both codings (Gray code and plain binary) and every candidate
alpha0, the counts above the threshold are compared with the counts
extrapolated from just below it; the shortfall is the share of replaced
blocks, pooled over the planes.

The message is also read out as BPCS would: planes from the lowest, blocks
in raster order, every block with complexity alpha0 or more, 64 bits row by
row; a block whose complexity is above 1 - alpha0 is taken as conjugated
(the record of conjugations is tool specific and not read). The stream is
checked for a file signature or text.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gui.sherloq_app.core.stego_extract import _classify

B = 8
MAXC = 2 * B * (B - 1)  # 112 neighbour pairs in a block
K_RANGE = range(22, 52)  # candidate thresholds k / 112 (0.2 .. 0.46)
SPREAD = 0.25  # relative error of the extrapolated count, per plane
EMPTY = 0.05  # a plane's band above alpha0 counts as emptied below this share of its expected natural blocks
MIN_PLANES = 3  # emptied planes for a detection (clean photos: at most 2)
MIN_EXPECTED = 30.0  # blocks expected in the steps above for a plane to count
MIN_BLOCKS = 1000
PREVIEW = 4096
CHECKER = (np.indices((B, B)).sum(0) % 2).astype(np.uint8)


def gray_code(x: np.ndarray) -> np.ndarray:
    return x ^ (x >> 1)


def gray_decode(g: np.ndarray) -> np.ndarray:
    x = g.copy()
    s = g >> 1
    while s.any():
        x ^= s
        s >>= 1
    return x


def blocks(plane: np.ndarray) -> np.ndarray:
    """(n, 8, 8) blocks of a 0/1 plane in raster order."""
    h, w = plane.shape[0] // B * B, plane.shape[1] // B * B
    return plane[:h, :w].reshape(h // B, B, w // B, B).transpose(0, 2, 1, 3).reshape(-1, B, B)


def unblocks(blk: np.ndarray, h: int, w: int) -> np.ndarray:
    return blk.reshape(h // B, w // B, B, B).transpose(0, 2, 1, 3).reshape(h, w)


def complexity_counts(blk: np.ndarray) -> np.ndarray:
    """Changes between neighbouring bits of each block (0 .. 112)."""
    b = blk.astype(np.int8)
    return (np.abs(np.diff(b, axis=1)).sum((1, 2)) + np.abs(np.diff(b, axis=2)).sum((1, 2))).astype(np.int64)


def bit_planes(channel: np.ndarray, coding: str) -> list[np.ndarray]:
    c = channel.astype(np.uint8)
    if coding == "gray":
        c = gray_code(c)
    return [((c >> b) & 1).astype(np.uint8) for b in range(8)]


@dataclass
class PlaneStat:
    plane: int
    hist: np.ndarray  # blocks per complexity count 0 .. 112
    expected: float = 0.0
    observed: float = 0.0


@dataclass
class BPCSResult:
    channel: str
    coding: str  # "gray" or "binary"
    k0: int  # threshold alpha0 = k0 / 112
    share: float  # replaced share of the blocks just above the threshold
    z: float
    planes: list[PlaneStat] = field(default_factory=list)
    used: list[int] = field(default_factory=list)  # planes that show the drop

    @property
    def alpha0(self) -> float:
        return self.k0 / MAXC

    @property
    def flagged(self) -> bool:
        return len(self.used) >= MIN_PLANES

    @property
    def label(self) -> str:
        return f"{self.channel}, {'Gray code' if self.coding == 'gray' else 'binary'} planes, alpha0 {self.alpha0:.2f}"


@dataclass
class BPCSReport:
    results: list[BPCSResult] = field(default_factory=list)
    stream: bytes = b""
    kind: str = ""
    start: int = 0
    length: int | None = None
    notes: list[str] = field(default_factory=list)
    read: tuple[str, str, int] | None = None  # (channel, coding, k0) the readable data came from

    @property
    def best(self) -> BPCSResult | None:
        return max(self.results, key=lambda r: (r.flagged, len(r.used), r.z)) if self.results else None

    @property
    def flagged(self) -> bool:
        return self.best is not None and (self.best.flagged or bool(self.kind))

    @property
    def preview(self) -> str:
        body = self.stream[self.start : self.start + 200]
        return "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in body)

    def summary(self) -> str:
        b = self.best
        if b is None:
            return " ".join(self.notes) or "Nothing to test."
        if b.flagged:
            planes = ", ".join(str(p) for p in b.used)
            text = (
                f"<b>BPCS embedding likely</b>: in {b.label} the blocks just above the threshold are missing in bit planes "
                f"{planes} ({min(b.share, 1):.0%} of those expected were replaced over all planes, z {b.z:.0f}): every block "
                "complex enough was overwritten with random looking data."
            )
        else:
            text = (
                f"<b>No BPCS embedding found</b>: the block complexity of the bit planes falls smoothly across every threshold "
                f"(at most {len(b.used)} plane(s) emptied just above one threshold, at {b.label}; {MIN_PLANES} needed)."
            )
        if self.kind:
            extra = f", {self.length:,} bytes by its header" if self.length else ""
            text += f"<br><b>Readable data in the complex blocks</b>: {self.kind}{extra}: <tt>{self.preview[:80]}</tt>"
        return text + (" " + " ".join(self.notes) if self.notes else "")


def channels_of(image: np.ndarray) -> dict[str, np.ndarray]:
    if image.ndim == 2 or image.shape[2] == 1:
        return {"Gray": image.reshape(image.shape[:2])}
    im = image[..., :3]
    if np.array_equal(im[..., 0], im[..., 1]) and np.array_equal(im[..., 1], im[..., 2]):
        return {"Gray": im[..., 0]}
    return {"R": im[..., 2], "G": im[..., 1], "B": im[..., 0]}


def _bins(h: np.ndarray, k0: int) -> tuple[float, float, float]:
    """Blocks in the 8 complexity steps above k0 and in the two groups of 8
    below it. Groups of 8 hold one multiple of 8 each: block patterns of whole
    lines (flat areas, saturated regions, JPEG blocks) pile up there."""
    return float(h[k0 : k0 + 8].sum()), float(h[k0 - 8 : k0].sum()), float(h[k0 - 16 : k0 - 8].sum())


def _random_band() -> np.ndarray:
    """For each threshold k0: share of random blocks of complexity k0 or more
    that fall in the 8 steps above k0 (binomial, 112 fair coin changes)."""
    from math import comb

    pmf = np.array([comb(MAXC, k) for k in range(MAXC + 1)], float)
    pmf /= pmf.sum()
    tail = np.cumsum(pmf[::-1])[::-1]
    band = np.array([pmf[k : k + 8].sum() for k in range(MAXC + 1)])
    return band / np.maximum(tail, 1e-300)


RANDOM_BAND = _random_band()


def test_threshold(hists: list[np.ndarray], k0: int) -> tuple[float, float, list[int], list[tuple[float, float]]]:
    """Pooled replaced share and z for threshold k0 over the planes' complexity
    histograms: the blocks just above k0 against the trend of the two groups
    below it continued one group further (ratio held between 0.6 and 1.6).
    Replaced blocks are random and some land just above k0 too (many for a
    high k0): the share is measured against that floor."""
    gap_tot = room_tot = var_tot = 0.0
    used, per = [], []
    q = RANDOM_BAND[k0]
    for p, h in enumerate(hists):
        above, b1, b2 = _bins(h, k0)
        e = b1 * float(np.clip((b1 + 1) / (b2 + 1), 0.6, 1.6))
        per.append((e, above))
        floor = float(h[k0:].sum()) * q  # what a fully replaced plane would still show
        if e - floor < MIN_EXPECTED:
            continue
        gap_tot += e - above
        room_tot += e - floor
        var_tot += e + (SPREAD * e) ** 2
        if above <= floor + EMPTY * (e - floor):
            used.append(p)
    if room_tot <= 0:
        return 0.0, 0.0, [], per
    return gap_tot / room_tot, float(gap_tot / np.sqrt(var_tot)), used, per


def analyse(image: np.ndarray, preview: int = PREVIEW) -> BPCSReport:
    rep = BPCSReport()
    chans = channels_of(image)
    h, w = next(iter(chans.values())).shape
    if (h // B) * (w // B) < MIN_BLOCKS:
        rep.notes.append("Too few 8 x 8 blocks for the statistics.")
        return rep
    for name, ch in chans.items():
        for coding in ("gray", "binary"):
            hists = [np.bincount(complexity_counts(blocks(p)), minlength=MAXC + 1) for p in bit_planes(ch, coding)]
            tests = {k0: test_threshold(hists, k0) for k0 in K_RANGE}
            k0 = max(tests, key=lambda k: (len(tests[k][2]), tests[k][1]))
            share, z, used, per = tests[k0]
            stats = [PlaneStat(p, hh, e, o) for p, (hh, (e, o)) in enumerate(zip(hists, per))]
            rep.results.append(BPCSResult(name, coding, k0, share, z, stats, used))
    # read the complex blocks with every threshold in every channel and
    # coding, strongest first: a short message hides from the statistics
    # (it fills the noisy low planes first) but not from reading
    for res in sorted(rep.results, key=lambda r: -r.z):
        cache = [(blk, complexity_counts(blk)) for blk in (blocks(p) for p in bit_planes(chans[res.channel], res.coding)[:2])]
        for k0 in [res.k0] + [k for k in K_RANGE if k != res.k0]:
            s = _read(cache, k0, preview)
            kind, _, start, length = _classify(s, len(s))
            if res is rep.best and k0 == res.k0 and not rep.stream:
                rep.stream = s
            if kind:
                label = f"{res.channel}, {'Gray code' if res.coding == 'gray' else 'binary'} planes, alpha0 {k0 / MAXC:.2f}"
                rep.stream, rep.kind, rep.start, rep.length = s, f"{kind} (read in {label})", start, length
                rep.read = (res.channel, res.coding, k0)
                return rep
    return rep


def _read(cache: list[tuple[np.ndarray, np.ndarray]], k0: int, max_bytes: int) -> bytes:
    out, total = [], 0
    for blk, c in cache:
        m = c >= k0
        sel = blk[m].copy()
        sel[c[m] > MAXC - k0] ^= CHECKER
        if len(sel):
            out.append(np.packbits(sel.reshape(len(sel), B * B), axis=1).reshape(-1))
        total += len(sel) * 8
        if total >= max_bytes:
            break
    return (np.concatenate(out).tobytes() if out else b"")[:max_bytes]


def read_stream(channel: np.ndarray, coding: str, k0: int, max_bytes: int | None = None) -> bytes:
    """The bytes BPCS reading gives: planes from the lowest, complex blocks in raster order, 64 bits each."""
    out = []
    total = 0
    for p in bit_planes(channel, coding):
        blk = blocks(p)
        c = complexity_counts(blk)
        sel = blk[c >= k0].copy()
        conj = c[c >= k0] > MAXC - k0
        sel[conj] ^= CHECKER
        if len(sel):
            out.append(np.packbits(sel.reshape(len(sel), B * B), axis=1).reshape(-1))
        total += len(sel) * 8
        if max_bytes is not None and total >= max_bytes:
            break
    data = np.concatenate(out).tobytes() if out else b""
    return data[:max_bytes] if max_bytes is not None else data


def embed(channel: np.ndarray, data: bytes, k0: int = 34, coding: str = "gray", rng=None) -> np.ndarray:
    """BPCS embedding of ``data`` (for tests and simulations): 8 bit channel in and out.
    The message is padded with random bytes to fill every complex block when
    ``rng`` is given, else it stops after the data."""
    nbytes = len(data)
    planes = bit_planes(channel, coding)
    h, w = channel.shape[0] // B * B, channel.shape[1] // B * B
    pos = 0
    for b in range(8):
        blk = blocks(planes[b])
        c = complexity_counts(blk)
        idx = np.flatnonzero(c >= k0)
        if pos < nbytes:
            n = min(len(idx), -(-(nbytes - pos) // 8))
        elif rng is not None:
            n = len(idx)
        else:
            break
        chunk = np.frombuffer(data[pos : pos + n * 8], np.uint8)
        if len(chunk) < n * 8:
            pad = rng.integers(0, 256, n * 8 - len(chunk), dtype=np.uint8) if rng is not None else np.zeros(n * 8 - len(chunk), np.uint8)
            chunk = np.concatenate([chunk, pad])
        pos += n * 8
        msg = np.unpackbits(chunk).reshape(n, B, B)
        mc = complexity_counts(msg)
        msg[mc < k0] ^= CHECKER  # conjugate simple message blocks
        blk = blk.copy()
        blk[idx[:n]] = msg
        planes[b] = planes[b].copy()
        planes[b][:h, :w] = unblocks(blk, h, w)
    val = np.zeros(channel.shape, np.uint8)
    for b in range(8):
        val |= planes[b].astype(np.uint8) << b
    if coding == "gray":
        val = gray_decode(val)
    return val
