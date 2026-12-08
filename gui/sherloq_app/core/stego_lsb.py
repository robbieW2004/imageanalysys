"""Steganalysis of least significant bit (LSB) replacement in pixels.

LSB replacement, the method of most simple hiding tools, overwrites the
lowest bit of pixel values with message bits. That swaps values only inside
the pairs (0, 1), (2, 3), ... (254, 255) and never across them, which three
classic tests pick up:

* Chi square attack (A. Westfeld and A. Pfitzmann, "Attacks on
  steganographic systems", Information Hiding 1999): embedding evens out the
  two counts of every pair. Run along the pixels in scan order, it shows
  where a sequentially embedded message ends. Smooth histograms (small or
  heavily compressed images) pass the test without any message, so the
  curve is only read where the two estimators below find embedding.
* RS analysis (J. Fridrich, M. Goljan and R. Du, "Reliable detection of LSB
  steganography in color and grayscale images", ACM MM&Sec 2001): flipping
  LSBs makes groups of pixels smoother or noisier in proportions that depend
  on how much was already flipped; the estimate is the embedding rate.
* Sample pair analysis (S. Dumitrescu, X. Wu and Z. Wang, "Detection of LSB
  steganography via sample pair analysis", IEEE Trans. Signal Processing
  51(7), 2003): counts of neighbouring pixel pairs give a quadratic whose root
  is the share of changed pixels.

The estimates are embedding rates in bits per pixel and channel (1 = every
LSB carries message bits). A block map of the sample pair estimate shows
where a message sits when it does not fill the image. LSB matching (adding
or subtracting 1 at random) does not leave these traces and is not detected.
JPEG decoding leaves no room for LSB messages, so the tests are meant for
PNG, BMP, TIFF and other lossless files.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2 as chi2_dist

CHUNK = 512  # rows per pass, keeps memory flat on large images
FLAG = 0.06  # both estimates above this: possible embedding (clean noisy or processed images reach about 0.15)
STRONG = 0.25  # both estimates above this: embedding
STEPS = 100  # points on the chi square curve
WINDOW = 9  # slices per chi square window
BLOCK = 64


def channels(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Named 2D planes of a gray, BGR or BGRA image."""
    img = np.asarray(image)
    if img.ndim == 2:
        return [("Gray", img)]
    names = {1: ["Gray"], 3: ["Blue", "Green", "Red"], 4: ["Blue", "Green", "Red", "Alpha"]}.get(
        img.shape[2], [f"Channel {i}" for i in range(img.shape[2])]
    )
    return [(n, img[:, :, i]) for i, n in enumerate(names)]


# Sample pair analysis --------------------------------------------------------


def _pair_counts(u: np.ndarray, v: np.ndarray) -> tuple[int, int, int]:
    even = (v & 1) == 0
    lt, gt = u < v, u > v
    x = int(np.count_nonzero((even & lt) | (~even & gt)))
    y = int(np.count_nonzero((even & gt) | (~even & lt)))
    k = int(np.count_nonzero((u >> 1) == (v >> 1)))
    return x, y, k


def _spa_root(x, y, k, pairs):
    """Share of changed samples from the sample pair counts (vectorized); the
    embedding rate is twice this."""
    x, y, k, pairs = (np.asarray(a, np.float64) for a in (x, y, k, pairs))
    a = 2 * k
    b = 2 * (2 * x - pairs)
    c = y - x
    disc = np.maximum(b * b - 4 * a * c, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = (-b + np.sqrt(disc)) / (2 * a)
        r2 = (-b - np.sqrt(disc)) / (2 * a)
        lin = np.where(b != 0, -c / b, 0.0)
    root = np.where(np.abs(r1) < np.abs(r2), r1, r2)
    return np.where(a > 0, root, lin)


def spa(plane: np.ndarray) -> float:
    """Sample pair estimate of the LSB embedding rate (0 to 1) of one plane."""
    p = np.asarray(plane)
    h, w = p.shape
    if h < 2 or w < 2:
        return 0.0
    x = y = k = pairs = 0
    for r0 in range(0, h, CHUNK):
        c = p[r0 : min(h, r0 + CHUNK + 1)].astype(np.int16)
        rows = min(CHUNK, h - r0)
        for u, v in ((c[:rows, :-1], c[:rows, 1:]), (c[:-1], c[1:])):
            if u.size:
                cx, cy, ck = _pair_counts(u, v)
                x, y, k, pairs = x + cx, y + cy, k + ck, pairs + u.size
    return float(np.clip(2 * _spa_root(x, y, k, pairs), 0, 1))


def spa_map(plane: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Sample pair estimate per ``block`` x ``block`` tile (pairs inside it)."""
    p = np.asarray(plane)
    rows, cols = p.shape[0] // block, p.shape[1] // block
    out = np.zeros((rows, cols))
    if rows == 0 or cols == 0:
        return out
    w = cols * block
    for i in range(rows):
        c = p[i * block : (i + 1) * block, :w].astype(np.int16)
        acc = np.zeros((4, cols))
        for u, v in ((c[:, :-1], c[:, 1:]), (c[:-1], c[1:])):
            even = (v & 1) == 0
            lt, gt = u < v, u > v
            inds = ((even & lt) | (~even & gt), (even & gt) | (~even & lt), (u >> 1) == (v >> 1), np.ones(u.shape, bool))
            for n, ind in enumerate(inds):
                if ind.shape[1] < w:  # horizontal pairs: drop the ones that cross into the next tile
                    ind = np.concatenate([ind, np.zeros((ind.shape[0], 1), bool)], 1)
                    ind = ind.reshape(ind.shape[0], cols, block)
                    ind[:, :, -1] = False
                    acc[n] += ind.sum((0, 2))
                else:
                    acc[n] += ind.reshape(ind.shape[0], cols, block).sum((0, 2))
        out[i] = 2 * _spa_root(*acc)
    return np.clip(out, 0, 1)


# RS analysis ------------------------------------------------------------------

def _rs_counts(p: np.ndarray, flip: bool) -> np.ndarray:
    """Regular minus singular group shares for the masks M = (0, 1, 1, 0) and
    -M on groups of four horizontal pixels."""
    h, w = p.shape
    w4 = w // 4 * 4
    tot = np.zeros(4)
    for r0 in range(0, h, CHUNK):
        g = p[r0 : r0 + CHUNK, :w4].astype(np.int16)
        if flip:
            g ^= 1
        a0, a1, a2, a3 = g[:, 0::4], g[:, 1::4], g[:, 2::4], g[:, 3::4]
        f0 = np.abs(a1 - a0) + np.abs(a2 - a1) + np.abs(a3 - a2)
        for n, (b1, b2) in enumerate(((a1 ^ 1, a2 ^ 1), (((a1 + 1) ^ 1) - 1, ((a2 + 1) ^ 1) - 1))):
            f = np.abs(b1 - a0) + np.abs(b2 - b1) + np.abs(a3 - b2)
            tot[2 * n] += np.count_nonzero(f > f0)
            tot[2 * n + 1] += np.count_nonzero(f < f0)
    tot /= max(h * (w4 // 4), 1)
    return np.array([tot[0] - tot[1], tot[2] - tot[3]])


def rs(plane: np.ndarray) -> float:
    """RS estimate of the LSB embedding rate (0 to 1) of one plane."""
    p = np.asarray(plane)
    if p.shape[1] < 4:
        return 0.0
    d0, dn0 = _rs_counts(p, False)
    d1, dn1 = _rs_counts(p, True)
    a = 2 * (d1 + d0)
    b = dn0 - dn1 - d1 - 3 * d0
    c = d0 - dn0
    if abs(a) < 1e-12:
        x = -c / b if abs(b) > 1e-12 else 0.0
    else:
        disc = max(b * b - 4 * a * c, 0.0)
        x = min(((-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a)), key=abs)
    if abs(x - 0.5) < 1e-12:
        return 1.0
    return float(np.clip(x / (x - 0.5), 0, 1))


# Chi square attack ---------------------------------------------------------------


def pair_chi_square(hist: np.ndarray) -> float:
    """Westfeld's probability of embedding from a value histogram whose
    length is even: high when the two counts of every pair (2i, 2i + 1) agree."""
    h = np.asarray(hist, np.float64).reshape(-1, 2)
    expected = h.sum(1) / 2
    use = expected > 4
    if use.sum() < 2:
        return 0.0
    stat = float((((h[use, 0] - expected[use]) ** 2) / expected[use]).sum())
    return float(chi2_dist.sf(stat, use.sum() - 1))


def chi_square_curve(plane: np.ndarray, steps: int = STEPS, window: int = WINDOW) -> np.ndarray:
    """Probability of embedding along the image in row order: the pixels are
    cut into ``steps`` slices and each point tests a window of ``window``
    slices centred on it. A cumulative test (Westfeld's original plot) lags
    behind the end of a message; a sliding window ends where it ends."""
    flat = np.asarray(plane).ravel()
    edges = np.linspace(0, flat.size, steps + 1).astype(np.int64)
    hists = np.stack([np.bincount(flat[edges[i] : edges[i + 1]], minlength=256)[:256] for i in range(steps)])
    out = np.zeros(steps)
    half = window // 2
    for i in range(steps):
        out[i] = pair_chi_square(hists[max(0, i - half) : i + half + 1].sum(0))
    return out


def sequential_extent(curve: np.ndarray, level: float = 0.5, share: float = 0.7) -> float:
    """Share of the image (from the top) that a message written in scan order
    covers: the furthest point up to which at least ``share`` of the chi
    square curve lies above ``level``. With embedding the probability is high
    on average but dips where few value pairs are populated, so a single dip
    does not end the run. 0 when the curve starts low."""
    c = np.asarray(curve)
    if c.size == 0:
        return 0.0
    above = np.cumsum(c >= level) / np.arange(1, c.size + 1)
    ok = np.flatnonzero((above >= share) & (c >= level))
    return float((ok[-1] + 1) / c.size) if ok.size else 0.0


# Report ----------------------------------------------------------------------------


@dataclass
class ChannelResult:
    name: str
    spa: float
    rs: float
    chi: np.ndarray  # chi square curve
    pixels: int

    @property
    def rate(self) -> float:
        """The lower of the two estimates: both must agree to flag."""
        return min(self.spa, self.rs)

    @property
    def flagged(self) -> bool:
        return self.rate >= FLAG

    @property
    def sequential(self) -> float:
        return sequential_extent(self.chi)

    @property
    def payload_bytes(self) -> int:
        return int(self.rate * self.pixels / 8)


@dataclass
class LsbReport:
    channels: list[ChannelResult]
    block: int
    block_map: np.ndarray  # mean sample pair estimate over the channels per block
    lossy: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> list[ChannelResult]:
        return [] if self.lossy else [c for c in self.channels if c.flagged]

    def summary(self) -> str:
        rows = "".join(
            f"<tr><td>{c.name}</td><td align='right'>{c.spa:.3f}</td><td align='right'>{c.rs:.3f}</td>"
            f"<td align='right'>{c.sequential * 100:.0f}%</td>"
            f"<td align='right'>{'about ' + format(c.payload_bytes, ',') + ' bytes' if c.flagged else ''}</td></tr>"
            for c in self.channels
        )
        table = (
            "<table cellspacing='6'><tr><th>Channel</th><th>Sample pairs</th><th>RS</th>"
            "<th>Chi square &gt; 0.5 over</th><th>Payload</th></tr>" + rows + "</table>"
        )
        flagged = self.flagged
        if flagged:
            strong = max(c.rate for c in flagged) >= STRONG
            head = (
                f"<b>{'LSB embedding found' if strong else 'Possible LSB embedding'}</b> in "
                f"{', '.join(c.name for c in flagged)}: both estimators put the rate at "
                f"{max(c.rate for c in flagged):.2f} bits per pixel."
            )
            if not strong:
                head += (
                    " Rates up to about 0.15 also occur in clean images that are very noisy or heavily processed "
                    "(astronomy, low light, some scans); a message usually shows in every channel it was written to."
                )
            seq = [c for c in flagged if c.sequential >= 0.05 and c.sequential < 0.98]
            if seq:
                head += (
                    f" The chi square curve stays high over the first {seq[0].sequential * 100:.0f}% of "
                    f"{seq[0].name}: a message written in row order ends there."
                )
            head += " Try LSB Extraction to read it."
        else:
            head = (
                f"<b>No LSB replacement found</b> (both estimates below {FLAG:g} bits per pixel in every channel). "
                "Messages shorter than a few percent of the capacity, LSB matching and embedding in transform "
                "coefficients are not detected."
            )
        if self.lossy:
            head = (
                "<b>Not applicable: the file is a JPEG.</b> Decoding rewrites every pixel LSB, so no pixel LSB message "
                "survives in a JPEG file, and the estimates below are biased by the decoding (0.02 to 0.06 is normal). "
                "JPEG tools hide data in the DCT coefficients: use JPEG Steganalysis."
            )
        return head + table + "".join(f"<br><i>{n}</i>" for n in self.notes)


def analyse(image: np.ndarray, block: int = BLOCK, lossy: bool = False) -> LsbReport:
    planes = []
    notes = []
    for name, p in channels(image):
        if p.dtype != np.uint8:
            p = np.clip(p, 0, 255).astype(np.uint8)
        if name == "Alpha" and p.min() == p.max():
            notes.append("The alpha channel is constant and was skipped.")
            continue
        planes.append((name, np.ascontiguousarray(p)))

    def one(item):
        name, p = item
        return ChannelResult(name, spa(p), rs(p), chi_square_curve(p), p.size), spa_map(p, block)

    with ThreadPoolExecutor(max_workers=min(len(planes), os.cpu_count() or 1) or 1) as pool:
        done = list(pool.map(one, planes))
    results = [d[0] for d in done]
    block_map = np.mean([d[1] for d in done], 0) if done else np.zeros((0, 0))
    return LsbReport(results, block, block_map, lossy, notes)
