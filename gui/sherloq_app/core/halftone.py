"""Halftone screen consistency: scans of printed matter.

Offset and laser printers reproduce grey and colour with a regular screen of
dots (R. Ulichney, "Digital Halftoning", MIT Press 1987, gives the
theory); a scan of a print carries that screen as a few sharp peaks in the
power spectrum, at the screen's frequency and angle (and its harmonics).
Content pasted into the scan afterwards, or retouched with a brush, blur or
clone that smooths, lacks the screen; content cut from another print brings
its own screen at another frequency or angle.

Method: the page's screen is found as the strong local maxima of the averaged
block power spectrum (Welch's method, P. Welch, IEEE Trans. Audio and
Electroacoustics 15(2), 1967) against the median power at the same radius.
Every block is then scored by how far the power at those frequencies rises
above the power at the same radius elsewhere (screen strength, dB). Screen
strength depends on tone: paper white and solid ink have no dots, mid tones
the strongest pattern. So each block is compared with what the page's own
blocks of the same tone show, and blocks far below are marked as missing the
screen. Blocks that have lost the page's screen and whose strongest peak lies
where the page has no periodic structure, repeated in the blocks around
them, are marked as carrying a foreign screen.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

BLOCK = 64
STEP = 32
MIN_RADIUS = 4  # frequency bins (of BLOCK); lower frequencies are image content
PEAK_DB = 9.0  # a screen peak rises this far above its radius' median
MAX_PEAKS = 8  # in one half plane
MISSING_DB = 6.0  # blocks this far (and at least 3 robust sd) below their tone's typical strength miss the screen
FOREIGN_DB = 9.0
ABSENT_DB = 6.0  # screen strength below this: hardly above the content at the screen's frequencies
FOREIGN_OVER_DB = 3.0  # a foreign screen outshines this page's own screen in the block by this much
ISOLATION_DB = 6.0  # a peak rises this far above everything two bins around it
QUIET_DB = 4.0  # page mean spectrum this close to its radius median: no periodic structure there
TONE_BINS = 12
CHUNK_ROWS = 4  # block rows transformed at once (memory)
MIN_BLOCKS = 2  # marked blocks must touch at least one other (blocks overlap by half)
MIN_COVER, MAX_COVER = 0.12, 0.88  # ink coverage range in which a screen must show


@dataclass
class Peak:
    fy: int  # frequency bin (centred spectrum coordinates, relative to DC)
    fx: int
    strength: float  # dB above the radius median
    cy: float = 0.0  # sub bin position (power centroid around the peak)
    cx: float = 0.0

    @property
    def period(self) -> float:
        return BLOCK / float(np.hypot(self.cx or self.fx, self.cy or self.fy))

    @property
    def angle(self) -> float:
        """Screen angle in degrees, 0 to 90 (a square screen repeats every 90)."""
        a = float(np.degrees(np.arctan2(-(self.cy or self.fy), self.cx or self.fx))) % 90
        return 0.0 if a > 89.5 else a


@dataclass
class Halftone:
    peaks: list[Peak]
    strength: np.ndarray  # per block, dB
    cover: np.ndarray  # per block ink coverage 0..1
    expected: np.ndarray  # per block, the tone's typical strength
    missing: np.ndarray  # bool per block
    foreign: np.ndarray  # bool per block
    shape: tuple[int, int]
    dpi: float | None = None
    checkable: np.ndarray | None = None  # bool per block: tones in which a screen must show
    notes: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.peaks)

    def block_box(self, by: int, bx: int) -> tuple[int, int, int, int]:
        return bx * STEP, by * STEP, BLOCK, BLOCK

    def mask(self, which: str = "missing") -> np.ndarray:
        """Pixel mask of the marked blocks."""
        sel = self.missing if which == "missing" else self.foreign
        out = np.zeros(self.shape, bool)
        for by, bx in zip(*np.nonzero(sel)):
            out[by * STEP : by * STEP + BLOCK, bx * STEP : bx * STEP + BLOCK] = True
        return out

    def summary(self) -> str:
        if not self.found:
            return (
                "No halftone screen found: not a scan of printed matter, scanned with descreening, or reduced so "
                "far that the dots are gone. The test does not apply."
            )
        main = max(fundamentals(self.peaks), key=lambda p: p.strength)
        txt = (
            f"Halftone screen found: {len(self.peaks)} peak(s), strongest periodicity {main.period:.2f} px at "
            f"{main.angle:.1f}° (counter-clockwise, modulo 90)"
        )
        if self.dpi:
            txt += f", {self.dpi / main.period:.0f} per inch at {self.dpi:.0f} dpi"
        txt += "."
        txt += f" {int(self.checkable.sum()) if self.checkable is not None else 0} blocks in printable tones checked;"
        nm, nf = int(self.missing.sum()), int(self.foreign.sum())
        if not nm and not nf:
            return txt + " the screen is present throughout."
        parts = []
        if nm:
            parts.append(f"{nm} block(s) lack the screen")
        if nf:
            parts.append(f"{nf} block(s) carry another screen or periodic pattern")
        return txt + " " + " and ".join(parts) + "."


def _gray(image: np.ndarray) -> np.ndarray:
    return (cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image).astype(np.float32)


def _channels(image: np.ndarray) -> list[np.ndarray]:
    """Grey plus, for colour, each channel: cyan, magenta and yellow screens show best in red, green and blue."""
    if image.ndim == 3:
        return [_gray(image)] + [image[..., c].astype(np.float32) for c in range(3)]
    return [_gray(image)]


def _block_spectra(plane: np.ndarray, window: np.ndarray, r0: int, r1: int, nx: int) -> np.ndarray:
    """Power spectra of the blocks in block rows r0..r1 (rows, cols, BLOCK, BLOCK), DC centred."""
    sub = plane[r0 * STEP : (r1 - 1) * STEP + BLOCK]
    view = np.lib.stride_tricks.sliding_window_view(sub, (BLOCK, BLOCK))[::STEP, ::STEP][: r1 - r0, :nx]
    blocks = view - view.mean(axis=(2, 3), keepdims=True)
    spec = np.abs(np.fft.fft2(blocks * window)) ** 2
    return np.fft.fftshift(spec, axes=(2, 3)).astype(np.float32)


def _chunks(ny: int):
    for r0 in range(0, ny, CHUNK_ROWS):
        yield r0, min(r0 + CHUNK_ROWS, ny)


def _radius() -> np.ndarray:
    f = np.arange(BLOCK) - BLOCK // 2
    return np.hypot(*np.meshgrid(f, f, indexing="ij"))


def _radial_median(spec: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """Median of the spectrum over each integer radius, as an image."""
    r = np.round(rad).astype(int)
    out = np.zeros_like(spec)
    for k in range(r.max() + 1):
        sel = r == k
        out[sel] = np.median(spec[sel])
    return out


def _isolation(rel: np.ndarray) -> np.ndarray:
    """How far each bin rises above the highest bin two steps around it: a
    screen gives isolated points, straight edges give lines through DC."""
    ring = np.ones((5, 5), np.uint8)
    ring[1:4, 1:4] = 0
    return rel - cv.dilate(rel.astype(np.float32), ring)


def find_peaks(mean_spec: np.ndarray) -> list[Peak]:
    rad = _radius()
    log = 10 * np.log10(mean_spec + 1e-12)
    rel = log - 10 * np.log10(_radial_median(mean_spec, rad) + 1e-12)
    local_max = (rel >= cv.dilate(rel, np.ones((3, 3), np.uint8))) & (_isolation(rel) >= ISOLATION_DB)
    c = BLOCK // 2
    ys, xs = np.nonzero(local_max & (rel >= PEAK_DB) & (rad >= MIN_RADIUS) & (rad <= c - 1))
    peaks = []
    for y, x in zip(ys, xs):
        fy, fx = y - c, x - c
        if fy > 0 or (fy == 0 and fx < 0):  # one half plane: the spectrum of a real image is symmetric
            continue
        if fy % (BLOCK // 8) == 0 and fx % (BLOCK // 8) == 0:  # the 8 pixel JPEG block grid
            continue
        win = np.pad(mean_spec, 1, mode="wrap")[y : y + 3, x : x + 3]
        wy, wx = np.mgrid[-1:2, -1:2]
        cy, cx = fy + float((win * wy).sum() / win.sum()), fx + float((win * wx).sum() / win.sum())
        peaks.append(Peak(int(fy), int(fx), float(rel[y, x]), cy, cx))
    peaks.sort(key=lambda p: -p.strength)
    return peaks[:MAX_PEAKS]


def fundamentals(peaks: list[Peak]) -> list[Peak]:
    """Peaks that are not harmonics (sums, differences, doubles) of lower frequency ones."""
    out: list[Peak] = []
    for p in sorted(peaks, key=lambda q: np.hypot(q.fy, q.fx)):
        vecs = [(q.fy, q.fx) for q in out] + [(-q.fy, -q.fx) for q in out]
        combos = [(a[0] + b[0], a[1] + b[1]) for i, a in enumerate(vecs) for b in vecs[i:]]
        if not any(abs(p.fy - c[0]) <= 1 and abs(p.fx - c[1]) <= 1 or abs(p.fy + c[0]) <= 1 and abs(p.fx + c[1]) <= 1 for c in combos):
            out.append(p)
    return out


def _peak_mask(peaks: list[Peak], grow: int = 1) -> np.ndarray:
    c = BLOCK // 2
    m = np.zeros((BLOCK, BLOCK), bool)
    for p in peaks:
        for sy, sx in ((p.fy, p.fx), (-p.fy, -p.fx)):
            m[max(c + sy - grow, 0) : c + sy + grow + 1, max(c + sx - grow, 0) : c + sx + grow + 1] = True
    return m


def analyse(image: np.ndarray, dpi: float | None = None) -> Halftone:
    h, w = image.shape[:2]
    gray = _gray(image)
    window = np.outer(np.hanning(BLOCK), np.hanning(BLOCK)).astype(np.float32)
    ny, nx = max((h - BLOCK) // STEP + 1, 0), max((w - BLOCK) // STEP + 1, 0)
    empty = np.zeros((ny, nx), np.float32)
    res = Halftone([], empty, empty, empty, empty.astype(bool), empty.astype(bool), (h, w), dpi)
    if ny < 2 or nx < 2:
        res.notes.append("Image too small.")
        return res
    rad = _radius()
    planes = _channels(image)
    # pass 1: the page's mean spectrum per channel
    sums = [np.zeros((BLOCK, BLOCK), np.float64) for _ in planes]
    for r0, r1 in _chunks(ny):
        for k, plane in enumerate(planes):
            sums[k] += _block_spectra(plane, window, r0, r1, nx).sum((0, 1))
    means_spec = [sm / (ny * nx) for sm in sums]
    # the page's screen: peaks of the mean spectrum of any channel
    peaks: list[Peak] = []
    for spec in means_spec:
        for p in find_peaks(spec):
            if all(abs(p.fy - q.fy) > 1 or abs(p.fx - q.fx) > 1 for q in peaks):
                peaks.append(p)
    peaks.sort(key=lambda p: -p.strength)
    res.peaks = peaks[:MAX_PEAKS]
    # tone per block: ink coverage between the page's paper and its darkest ink
    means = np.lib.stride_tricks.sliding_window_view(gray, (BLOCK, BLOCK))[::STEP, ::STEP][:ny, :nx].mean(axis=(2, 3))
    paper, solid = np.percentile(gray, 99.5), np.percentile(gray, 0.5)
    res.cover = np.clip((paper - means) / max(paper - solid, 1.0), 0, 1).astype(np.float32)
    res.checkable = (res.cover >= MIN_COVER) & (res.cover <= MAX_COVER)
    if image.ndim == 3:
        # colour: some ink must be in mid coverage (solid red is solid magenta
        # and yellow: no dots at all, although its grey level is mid)
        mid = np.zeros_like(res.checkable)
        for c in range(3):
            plane = image[..., c].astype(np.float32)
            m = np.lib.stride_tricks.sliding_window_view(plane, (BLOCK, BLOCK))[::STEP, ::STEP][:ny, :nx].mean(axis=(2, 3))
            p_hi, p_lo = np.percentile(plane, 99.5), np.percentile(plane, 0.5)
            cov = (p_hi - m) / max(p_hi - p_lo, 1.0)
            mid |= (cov >= MIN_COVER) & (cov <= MAX_COVER)
        res.checkable &= mid
    if not res.found:
        return res
    # where the page as a whole shows no periodic structure (its screen, the
    # screen's harmonics and the JPEG grid all show in the page mean)
    page = sum(means_spec)
    page_rel = 10 * np.log10(page + 1e-12) - 10 * np.log10(_radial_median(page, rad) + 1e-12)
    quiet = cv.erode((page_rel < QUIET_DB).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    allowed = (rad >= MIN_RADIUS + 2) & (rad <= BLOCK // 2 - 1) & quiet
    band = (rad >= MIN_RADIUS) & (rad <= BLOCK // 2 - 1)
    funds = fundamentals(res.peaks)
    fund = _peak_mask(funds, 0)
    exclude = _peak_mask(res.peaks, 2)
    masks = []
    for p in funds:
        ring = (np.abs(rad - np.hypot(p.fy, p.fx)) <= 1.5) & ~exclude
        if ring.any():
            masks.append((_peak_mask([p]), ring))
    per_peak = np.zeros((len(masks), ny, nx), np.float32)
    own = np.zeros((ny, nx), np.float32)
    bestv = np.full((ny, nx), -np.inf, np.float32)
    best = np.zeros((ny, nx), np.int64)
    isolated = np.zeros((ny, nx), bool)
    # pass 2: per block measures, chunk by chunk
    for r0, r1 in _chunks(ny):
        specs = [_block_spectra(plane, window, r0, r1, nx) for plane in planes]
        total = sum(specs)
        # screen strength: for each fundamental of the page's screen(s), the
        # power at the peak over the mean power at its radius elsewhere; then
        # the second highest over peaks. Every square screen gives two
        # orthogonal peaks, so any ink present counts (colour prints: one
        # screen per ink, each in its own tones), while another screen or
        # texture that happens to hit one peak cannot stand in for the screen
        for k, (on, ring) in enumerate(masks):
            per_peak[k, r0:r1] = 10 * np.log10((total[..., on].mean(-1) + 1e-6) / (total[..., ring].mean(-1) + 1e-6))
        # foreign screen: the grey spectrum relative to its block median
        g = specs[0]
        rel = 10 * np.log10(g + 1e-12) - 10 * np.log10(np.median(g[..., band], -1) + 1e-12)[..., None, None]
        own[r0:r1] = np.where(fund, rel, -np.inf).reshape(r1 - r0, nx, -1).max(-1)
        relq = np.where(allowed, rel, -np.inf).reshape(r1 - r0, nx, -1)
        best[r0:r1] = relq.argmax(-1)
        bestv[r0:r1] = relq.max(-1)
        for by, bx in zip(*np.nonzero(bestv[r0:r1] >= FOREIGN_DB + 10 * np.log10(BLOCK))):
            r = np.where(allowed, rel[by, bx], -200).astype(np.float32)
            k = best[r0 + by, bx]
            isolated[r0 + by, bx] = _isolation(r)[k // BLOCK, k % BLOCK] >= ISOLATION_DB
    if not len(masks):
        res.notes.append("The screen's peaks could not be measured per block.")
        return res
    stack = np.sort(per_peak, 0)
    res.strength = (stack[-2] if len(masks) >= 2 else stack[-1]).astype(np.float32)
    # typical strength per tone from the page itself
    valid = res.checkable
    edges = np.linspace(MIN_COVER, MAX_COVER, TONE_BINS + 1)
    centres, typical = [], []
    for a, b in zip(edges, edges[1:]):
        sel = valid & (res.cover >= a) & (res.cover < b)
        if sel.sum() >= 5:
            centres.append((a + b) / 2)
            typical.append(np.median(res.strength[sel]))
    if len(centres) < 2:
        res.notes.append("Too few blocks in printable tones to learn the screen's strength per tone.")
        return res
    res.expected = np.interp(res.cover, centres, typical).astype(np.float32)
    resid = res.strength - res.expected
    spread = 1.4826 * float(np.median(np.abs(resid[valid] - np.median(resid[valid]))))
    margin = max(MISSING_DB, 3 * spread)
    # missing: far below the tone's typical strength and the screen hardly
    # above the content at its frequency (strong edges only weaken it)
    res.missing = valid & (resid < -margin) & (res.strength < ABSENT_DB) & (res.expected >= ABSENT_DB + MISSING_DB)
    # foreign screen: a strong isolated peak where the page has no periodic
    # structure, at the same place in the blocks around
    cand = valid & isolated
    agree = np.zeros_like(cand)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = np.roll(np.roll(best, dy, 0), dx, 1)
            nc = np.roll(np.roll(cand, dy, 0), dx, 1)
            agree |= nc & (np.abs(nb // BLOCK - best // BLOCK) <= 1) & (np.abs(nb % BLOCK - best % BLOCK) <= 1)
    # the strongest periodic structure of the block is not this page's screen
    res.foreign = cand & agree & (bestv >= own + FOREIGN_OVER_DB)
    res.missing &= ~res.foreign
    # a lone block is chance (an edge, a moire beat); a pasted or retouched
    # region covers several overlapping blocks
    n, labels, stats, _ = cv.connectedComponentsWithStats((res.missing | res.foreign).astype(np.uint8), connectivity=8)
    keep = np.isin(labels, [k for k in range(1, n) if stats[k, cv.CC_STAT_AREA] >= MIN_BLOCKS])
    res.missing &= keep
    res.foreign &= keep
    return res
