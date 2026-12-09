"""Steganalysis of pixel value differencing (PVD) embedding.

Wu and Tsai's PVD hides more bits where the image is busy: the pixels are
taken in pairs, the difference d of each pair falls in a range of a fixed
table ([0, 7], [8, 15], [16, 31], [32, 63], [64, 127], [128, 255] in the
usual table), and the pair is changed so that |d| becomes the range's lower
bound plus the next log2(width) message bits. Pairs whose change could push
a pixel out of 0..255 are skipped (the "falling off" check, which the reader
repeats on the marked pair). Many tools apply this per colour channel.

The embedded pairs' differences are spread evenly over their range, so the
histogram of |d| over the embedding pairs turns into steps: flat inside each
range, with jumps at the range bounds (X.-P. Zhang and S.-Z. Wang,
"Vulnerability of pixel-value differencing steganography to histogram
analysis and modification for enhanced security", Pattern Recognition
Letters 25(3), 2004). Here the histogram of the embedding pairs (pixels 0
and 1, 2 and 3, ...) is compared with that of the pairs shifted by one
pixel (1 and 2, 3 and 4, ...), whose differences stay smooth; pairs that
cross an 8 pixel boundary are left out of that reference so JPEG blocking
does not bias it. The share p of embedded pairs is the least squares fit of

    h_aligned = h_shifted + p * (flat(h_shifted) - h_shifted)

where flat() spreads each range's count evenly. The shifted pairs are out of
phase with 4:2:0 chroma upsampling (pixels 0 and 1 share a chroma sample,
1 and 2 do not), so JPEG images bias them; the same fit is therefore also
made against the perpendicular pairs (rows 0 and 1, 2 and 3 for a row
scan), which keep the phase but differ where the image is anisotropic, and
the smaller of the two estimates is kept. Every channel (and the
three interleaved, as colour tools often do), row and column order, the
usual and a finer range table (widths 2, 2, 4, 4, 4, 8, ...) and the leading
5, 10, 25 and 50 percent of the pairs (a message starts at the first pair)
are tried; for the best one the message is read out (bits of
every pair in order) and checked for a file signature or text.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gui.sherloq_app.core.stego_extract import _classify

TABLES = {
    "wide": [0, 8, 16, 32, 64, 128, 256],  # Wu and Tsai: widths 8, 8, 16, 32, 64, 128
    "narrow": [0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256],  # a finer table: widths 2, 2, 4, 4, 4, 8, 8, 16, 16, 32, 32, 64, 64
}
FIT_MAX = 128  # |d| bins used in the fit
FLAG = 0.15  # estimated share of embedded pairs reported as PVD
STRONG = 0.3
MIN_Z = 6.0
MIN_PAIRS = 20000
PREFIXES = (0.05, 0.1, 0.25, 0.5, 1.0)  # messages are written from the first pair on: test the first part alone too
MIN_PREFIX_PAIRS = 5000
READ_LAYOUTS = 16  # channel, order and table combinations read out (all of them)
PREVIEW = 4096


@dataclass
class PVDResult:
    channel: str
    order: str  # "rows" or "columns"
    table: str
    rate: float  # estimated share of embedded pairs
    z: float
    h_aligned: np.ndarray
    h_shifted: np.ndarray
    prefix: float = 1.0  # share of the pairs (from the first) the fit covers
    h_perpendicular: np.ndarray | None = None

    @property
    def flagged(self) -> bool:
        return self.rate >= FLAG and self.z >= MIN_Z

    @property
    def label(self) -> str:
        part = "" if self.prefix >= 1 else f", first {self.prefix:.0%} of the pairs"
        return f"{self.channel} {self.order}, {self.table} table{part}"


@dataclass
class PVDReport:
    results: list[PVDResult] = field(default_factory=list)
    stream: bytes = b""
    kind: str = ""
    start: int = 0
    length: int | None = None
    notes: list[str] = field(default_factory=list)
    pairs: int = 0
    source: PVDResult | None = None  # the hypothesis the stream was read in

    @property
    def best(self) -> PVDResult | None:
        if not self.results:
            return None
        single = {}
        for r in self.results:
            if r.channel in "RGB" and len(r.channel) == 1:
                k = (r.order, r.table, r.prefix)
                single[k] = max(single.get(k, 0.0), r.rate)

        def plausible(r: PVDResult) -> bool:
            # all three channels embedded: each shows about the same share; one channel embedded: the sum dilutes it
            return r.channel != "RGB" or r.rate >= 0.8 * single.get((r.order, r.table, r.prefix), 0.0)

        return max(self.results, key=lambda r: (r.flagged and plausible(r), r.z))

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
            return " ".join(self.notes) or "No pixel pairs to test."
        if not b.flagged:
            text = (
                f"<b>No PVD embedding found</b>: the difference histograms of the pixel pairs show no steps at the range bounds "
                f"(highest estimate {b.rate:.0%} of pairs, z {b.z:.1f}, in {b.label}; {FLAG:.0%} and z {MIN_Z:g} needed)."
            )
            if self.kind:
                text = "<b>PVD message found</b> although the statistics stay low (a short message changes few pairs). " + text
        else:
            strength = "strong" if b.rate >= STRONG else "moderate"
            text = (
                f"<b>PVD embedding likely</b> ({strength}): in {b.label} about {min(b.rate, 1):.0%} of the pixel pairs have their "
                f"difference spread evenly over its range, the trace of pixel value differencing (z {b.z:.0f})."
            )
            if not self.kind:
                text += " The bits read from the pairs show no file signature or text (encrypted, another bit order, or another table)."
        if self.kind:
            extra = f", {self.length:,} bytes by its header" if self.length else ""
            text += f"<br><b>Readable message in the pair differences</b>: {self.kind}{extra}: <tt>{self.preview[:80]}</tt>"
        return text + (" " + " ".join(self.notes) if self.notes else "")


def channels_of(image: np.ndarray) -> dict[str, np.ndarray]:
    """Named 8 bit planes: R, G, B for colour (BGR input), Gray otherwise."""
    if image.ndim == 2 or image.shape[2] == 1:
        return {"Gray": image.reshape(image.shape[:2]).astype(np.int64)}
    im = image[..., :3].astype(np.int64)
    if np.array_equal(im[..., 0], im[..., 1]) and np.array_equal(im[..., 1], im[..., 2]):
        return {"Gray": im[..., 0]}
    return {"R": im[..., 2], "G": im[..., 1], "B": im[..., 0]}


def sequence(plane: np.ndarray, order: str) -> tuple[np.ndarray, np.ndarray]:
    """Samples in scan order and each sample's column (row for column order)."""
    p = plane if order == "rows" else plane.T
    h, w = p.shape
    return p.reshape(-1), np.tile(np.arange(w), h)


def _range_index(absd: np.ndarray, table: str) -> np.ndarray:
    return np.searchsorted(np.asarray(TABLES[table]), absd, side="right") - 1


def _pair_change(g1, g2, dnew):
    """Wu and Tsai: new pair whose difference is dnew, the change split between the two pixels."""
    d = g2 - g1
    m = dnew - d
    up, down = -(-m // 2), m // 2  # ceil, floor
    odd = (d % 2) == 1
    n1 = np.where(odd, g1 - up, g1 - down)
    n2 = np.where(odd, g2 + down, g2 + up)
    return n1, n2


def _usable(g1, g2, table: str) -> np.ndarray:
    """The falling off check: the pair can take the largest difference of its range."""
    t = np.asarray(TABLES[table])
    d = g2 - g1
    k = _range_index(np.abs(d), table)
    u = t[k + 1] - 1
    n1, n2 = _pair_change(g1, g2, np.where(d >= 0, u, -u))
    return (n1 >= 0) & (n1 <= 255) & (n2 >= 0) & (n2 <= 255)


def embed_sequence(seq: np.ndarray, bits: np.ndarray, table: str = "wide") -> tuple[np.ndarray, int]:
    """Embed ``bits`` into consecutive pairs of ``seq`` (int); returns the new sequence and the bits used."""
    t = np.asarray(TABLES[table])
    out = seq.astype(np.int64).copy()
    n = len(out) // 2
    g1, g2 = out[0 : 2 * n : 2], out[1 : 2 * n : 2]
    ok = _usable(g1, g2, table)
    d = g2 - g1
    k = _range_index(np.abs(d), table)
    nb = np.log2(t[k + 1] - t[k]).astype(int) * ok
    ends = np.cumsum(nb)
    used = np.searchsorted(ends, len(bits), side="left") + 1  # pairs needed
    used = min(used, n)
    bits = np.concatenate([np.asarray(bits, np.int64), np.zeros(max(0, int(ends[used - 1]) - len(bits)), np.int64)])
    starts = ends - nb
    val = np.zeros(n, np.int64)
    for j in range(int(nb[:used].max(initial=0))):
        sel = np.flatnonzero(nb[:used] > j)
        val[sel] = val[sel] * 2 + bits[starts[sel] + j]
    sel = np.flatnonzero(ok[:used])
    newabs = t[k[sel]] + val[sel]
    dnew = np.where(d[sel] >= 0, newabs, -newabs)
    n1, n2 = _pair_change(g1[sel], g2[sel], dnew)
    out[2 * sel], out[2 * sel + 1] = n1, n2
    return out, int(min(len(bits), ends[used - 1]))


def read_sequence(seq: np.ndarray, table: str = "wide", max_bytes: int | None = None) -> bytes:
    """The bit stream PVD reading gives: each usable pair's |d| minus its range's lower bound, MSB first."""
    t = np.asarray(TABLES[table])
    total = len(seq) // 2
    n = total if max_bytes is None else min(total, max_bytes * 8 + 1024)
    while True:
        g1, g2 = seq[0 : 2 * n : 2].astype(np.int64), seq[1 : 2 * n : 2].astype(np.int64)
        ok = _usable(g1, g2, table)
        absd = np.abs(g2 - g1)
        k = _range_index(absd, table)
        nb = np.log2(t[k + 1] - t[k]).astype(int)[ok]
        if max_bytes is None or n >= total or nb.sum() >= max_bytes * 8:
            break
        n = min(total, n * 4)  # many pairs skipped (saturated areas): read further
    v = (absd - t[k])[ok]
    width = int(nb.max(initial=1))
    shifts = np.arange(width - 1, -1, -1)
    bitmat = (v[:, None] >> shifts[None]) & 1
    mask = shifts[None] < nb[:, None]
    bits = bitmat[mask].astype(np.uint8)
    if max_bytes is not None:
        bits = bits[: max_bytes * 8]
    bits = bits[: len(bits) // 8 * 8]
    return np.packbits(bits).tobytes()


def histograms(plane: np.ndarray, order: str, prefix: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|d| histograms over the first ``prefix`` share of the scan: the
    embedding pairs (samples 0 and 1, 2 and 3, ...), the pairs shifted by one
    (leaving out pairs across a row end or an 8 pixel block boundary) and the
    perpendicular pairs (rows 0 and 1, 2 and 3 for row order), which share
    the embedding pairs' phase on the 2 pixel chroma and 8 pixel JPEG grids."""
    p2 = plane if order == "rows" else plane.T
    hgt, w = p2.shape
    seq, cols = p2.reshape(-1), np.tile(np.arange(w), hgt)
    if prefix < 1:
        k = int(len(seq) * prefix)
        seq, cols = seq[:k], cols[:k]
    n = len(seq) // 2
    a = np.abs(seq[1 : 2 * n : 2] - seq[0 : 2 * n : 2])
    m = (len(seq) - 1) // 2
    s1, s2 = seq[1 : 2 * m + 1 : 2], seq[2 : 2 * m + 2 : 2]
    c1, c2 = cols[1 : 2 * m + 1 : 2], cols[2 : 2 * m + 2 : 2]
    keep = (c2 == c1 + 1) & (c1 % 8 != 7)
    r = np.abs(s2 - s1)[keep]
    rows = max(2, min(hgt, len(seq) // w)) // 2 * 2
    v = np.abs(p2[1:rows:2] - p2[0:rows:2]).reshape(-1)
    hist = lambda x: np.bincount(x, minlength=256)[:256].astype(float)
    return hist(a), hist(r), hist(v)


def flatten(h: np.ndarray, table: str) -> np.ndarray:
    t = TABLES[table]
    out = h.copy()
    for lo, hi in zip(t[:-1], t[1:]):
        out[lo:hi] = h[lo:hi].mean()
    return out


def fit(ha: np.ndarray, hr: np.ndarray, table: str) -> tuple[float, float]:
    """Weighted least squares share p of embedded pairs and its z score.

    Besides the flattening, the fit allows the two histograms to differ
    smoothly (a wider or narrower spread, more or less blur), which pairs of
    different direction or phase do in natural and JPEG images; its z score
    is inflated by the excess scatter of the residuals."""
    if hr.sum() == 0 or ha.sum() == 0:
        return 0.0, 0.0
    hr = hr * ha.sum() / hr.sum()
    x = np.arange(len(hr), dtype=float)
    D = flatten(hr, table) - hr
    scale = x * np.gradient(hr)  # spread change
    blur = np.convolve(np.r_[hr[1::-1], hr, hr[-2:-4:-1]], [1, -2, 1], "same")[2:-2]  # second difference
    X = np.stack([D, scale, blur], 1)[:FIT_MAX]
    y = (ha - hr)[:FIT_MAX]
    var = (ha + hr)[:FIT_MAX] + 1.0
    sw = 1.0 / np.sqrt(var)
    Xw, yw = X * sw[:, None], y * sw
    if not np.any(Xw[:, 0]):
        return 0.0, 0.0
    coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ coef
    dof = max(len(yw) - X.shape[1], 1)
    disp = max(1.0, float(resid @ resid) / dof)
    try:
        cov = np.linalg.inv(Xw.T @ Xw) * disp
    except np.linalg.LinAlgError:
        return 0.0, 0.0
    p = float(coef[0])
    se = float(np.sqrt(max(cov[0, 0], 1e-18)))
    return p, p / se


def analyse(image: np.ndarray, preview: int = PREVIEW) -> PVDReport:
    rep = PVDReport()
    planes = channels_of(image)
    names = list(planes)
    if len(names) == 3:
        names.append("RGB")
    h, w = next(iter(planes.values())).shape
    rep.pairs = h * w // 2
    if rep.pairs < MIN_PAIRS:
        rep.notes.append("Too few pixel pairs for the statistics.")
        return rep
    for order in ("rows", "columns"):
        for prefix in PREFIXES:
            if rep.pairs * prefix < MIN_PREFIX_PAIRS:
                continue
            hists = {c: histograms(p, order, prefix) for c, p in planes.items()}
            if "RGB" in names:
                hists["RGB"] = tuple(sum(hists[c][i] for c in "RGB") for i in range(3))
            for c in names:
                ha, hs, hv = hists[c]
                for table in TABLES:
                    # both references must show the flattening: each alone is biased on some images
                    # (the shifted pairs by chroma subsampling and JPEG blocks, the perpendicular ones by anisotropy)
                    ps, zs = fit(ha, hs, table)
                    pv, zv = fit(ha, hv, table)
                    rep.results.append(PVDResult(c, order, table, min(ps, pv), min(zs, zv), ha, hs, prefix, hv))
    # read the message in the strongest layouts, flagged or not: a short
    # message hides from the histogram but not from reading
    tried = set()
    b = rep.best
    order = sorted(rep.results, key=lambda r: (r is not b, -r.z))
    for res in order:
        key = (res.channel, res.order, res.table)
        if key in tried:
            continue
        tried.add(key)
        if len(tried) > READ_LAYOUTS:
            break
        s_ = read_stream(planes, res, preview)
        kind, _, start, length = _classify(s_, rep.pairs)
        if res is b or (kind and not rep.kind):
            rep.stream, rep.source = s_, res
            rep.kind, rep.start, rep.length = kind, start, length
        if kind:
            if res is not b:
                rep.kind = kind + f" (read in {res.channel} {res.order}, {res.table} table)"
            break
    return rep


def read_stream(planes: dict[str, np.ndarray], res: PVDResult, max_bytes: int | None = None) -> bytes:
    if res.channel != "RGB":
        seq, _ = sequence(planes[res.channel], res.order)
        return read_sequence(seq, res.table, max_bytes)
    # interleaved: pair k of R, then of G, then of B
    seqs = [sequence(planes[c], res.order)[0] for c in "RGB"]
    n = len(seqs[0]) // 2
    inter = np.stack([s[: 2 * n].reshape(n, 2) for s in seqs], 1).reshape(-1)
    return read_sequence(inter, res.table, max_bytes)


def embed(image: np.ndarray, data: bytes, channel: str = "G", order: str = "rows", table: str = "wide") -> np.ndarray:
    """PVD embedding of ``data`` (for tests and simulations); BGR or gray uint8 in and out."""
    bits = np.unpackbits(np.frombuffer(data, np.uint8)).astype(np.int64)
    out = image.copy()
    if image.ndim == 2:
        targets = {"Gray": out}
        channel = "Gray"
    else:
        idx = {"R": 2, "G": 1, "B": 0}
        targets = {c: out[..., idx[c]] for c in "RGB"}
    if channel == "RGB":
        seqs = [sequence(targets[c].astype(np.int64), order)[0] for c in "RGB"]
        n = len(seqs[0]) // 2
        inter = np.stack([s[: 2 * n].reshape(n, 2) for s in seqs], 1).reshape(-1)
        new, _ = embed_sequence(inter, bits, table)
        parts = new.reshape(n, 3, 2)
        for i, c in enumerate("RGB"):
            s = seqs[i].copy()
            s[: 2 * n] = parts[:, i].reshape(-1)
            _put(targets[c], s, order)
    else:
        seq, _ = sequence(targets[channel].astype(np.int64), order)
        new, _ = embed_sequence(seq, bits, table)
        _put(targets[channel], new, order)
    return out


def _put(plane: np.ndarray, seq: np.ndarray, order: str) -> None:
    if order == "rows":
        plane[...] = seq.reshape(plane.shape).astype(plane.dtype)
    else:
        plane[...] = seq.reshape(plane.shape[::-1]).T.astype(plane.dtype)
