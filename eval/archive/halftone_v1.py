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
STRENGTH_PEAKS = 4  # a block's screen strength: median over the page's strongest peaks
MISSING_DB = 6.0  # blocks this far (and at least 3 robust sd) below their tone's typical strength miss the screen
FOREIGN_DB = 9.0
ABSENT_DB = 6.0  # screen strength below this: hardly above the content at the screen's frequencies
FOREIGN_SLACK_DB = 4.0  # a foreign screen may leave a little of this page's screen strength
ISOLATION_DB = 6.0  # a peak rises this far above everything two bins around it
QUIET_DB = 4.0  # page mean spectrum this close to its radius median: no periodic structure there
TONE_BINS = 12
MIN_BLOCKS = 2  # marked blocks must touch at least one other (blocks overlap by half)
MIN_COVER, MAX_COVER = 0.12, 0.88  # ink coverage range in which a screen must show


@dataclass
class Peak:
    fy: int  # frequency bin (centred spectrum coordinates, relative to DC)
    fx: int
    strength: float  # dB above the radius median

    @property
    def period(self) -> float:
        return BLOCK / float(np.hypot(self.fx, self.fy))

    @property
    def angle(self) -> float:
        """Screen angle in degrees, 0 to 90 (a square screen repeats every 90)."""
        return float(np.degrees(np.arctan2(-self.fy, self.fx))) % 90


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
        main = max(self.peaks, key=lambda p: p.strength)
        txt = f"Halftone screen found: {len(self.peaks)} peak(s), main period {main.period:.2f} px at {main.angle:.1f}°"
        if self.dpi:
            txt += f" (about {self.dpi / main.period:.0f} lines per inch at {self.dpi:.0f} dpi)"
        txt += "."
        valid = (self.cover >= MIN_COVER) & (self.cover <= MAX_COVER)
        txt += f" {int(valid.sum())} blocks in printable tones checked;"
        nm, nf = int(self.missing.sum()), int(self.foreign.sum())
        if not nm and not nf:
            return txt + " the screen is present throughout."
        parts = []
        if nm:
            parts.append(f"{nm} block(s) lack the screen")
        if nf:
            parts.append(f"{nf} block(s) carry another screen")
        return txt + " " + " and ".join(parts) + "."


def _gray(image: np.ndarray) -> np.ndarray:
    return (cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image).astype(np.float32)


def _channels(image: np.ndarray) -> list[np.ndarray]:
    """Grey plus, for colour, each channel: cyan, magenta and yellow screens show best in red, green and blue."""
    if image.ndim == 3:
        return [_gray(image)] + [image[..., c].astype(np.float32) for c in range(3)]
    return [_gray(image)]


def _block_spectra(plane: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Power spectra of all blocks (rows, cols, BLOCK, BLOCK), DC centred."""
    h, w = plane.shape
    ny, nx = (h - BLOCK) // STEP + 1, (w - BLOCK) // STEP + 1
    view = np.lib.stride_tricks.sliding_window_view(plane, (BLOCK, BLOCK))[::STEP, ::STEP][:ny, :nx]
    blocks = view - view.mean(axis=(2, 3), keepdims=True)
    spec = np.abs(np.fft.fft2(blocks * window)) ** 2
    return np.fft.fftshift(spec, axes=(2, 3)).astype(np.float32)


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
        peaks.append(Peak(int(fy), int(fx), float(rel[y, x])))
    peaks.sort(key=lambda p: -p.strength)
    return peaks[:MAX_PEAKS]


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
    spectra = [_block_spectra(p, window) for p in _channels(image)]
    # the page's screen: peaks of the mean spectrum of any channel
    peaks: list[Peak] = []
    for spec in spectra:
        for p in find_peaks(spec.reshape(-1, BLOCK, BLOCK).mean(0)):
            if all(abs(p.fy - q.fy) > 1 or abs(p.fx - q.fx) > 1 for q in peaks):
                peaks.append(p)
    peaks.sort(key=lambda p: -p.strength)
    res.peaks = peaks[:MAX_PEAKS]
    # tone per block: ink coverage between the page's paper and its darkest ink
    means = np.lib.stride_tricks.sliding_window_view(gray, (BLOCK, BLOCK))[::STEP, ::STEP][:ny, :nx].mean(axis=(2, 3))
    paper, solid = np.percentile(gray, 99.5), np.percentile(gray, 0.5)
    res.cover = np.clip((paper - means) / max(paper - solid, 1.0), 0, 1).astype(np.float32)
    if not res.found:
        return res
    # screen strength per block: for each of the page's strongest peaks, the
    # power at the peak over the mean power at its radius elsewhere; the median
    # over peaks, so that another screen or texture that happens to hit one of
    # them cannot stand in for the screen
    total = sum(spectra)
    exclude = _peak_mask(res.peaks, 2)
    per_peak = []
    for p in res.peaks[:STRENGTH_PEAKS]:
        on = _peak_mask([p])
        ring = (np.abs(rad - np.hypot(p.fy, p.fx)) <= 1.5) & ~exclude
        if not ring.any():
            continue
        per_peak.append(10 * np.log10((total[..., on].mean(-1) + 1e-6) / (total[..., ring].mean(-1) + 1e-6)))
    res.strength = np.median(np.stack(per_peak), 0).astype(np.float32)
    # typical strength per tone from the page itself
    valid = (res.cover >= MIN_COVER) & (res.cover <= MAX_COVER)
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
    # foreign screen: a strong peak elsewhere, at the same place in the blocks around
    gspec = spectra[0]
    rel = 10 * np.log10(gspec + 1e-12) - 10 * np.log10(np.median(gspec[..., (rad >= MIN_RADIUS) & (rad <= BLOCK // 2 - 1)], -1) + 1e-12)[..., None, None]
    # anywhere the page as a whole shows no periodic structure (its screen,
    # the screen's harmonics and the JPEG grid all show in the page mean)
    page = sum(s.reshape(-1, BLOCK, BLOCK).mean(0) for s in spectra)
    page_rel = 10 * np.log10(page + 1e-12) - 10 * np.log10(_radial_median(page, rad) + 1e-12)
    quiet = cv.erode((page_rel < QUIET_DB).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    allowed = (rad >= MIN_RADIUS + 2) & (rad <= BLOCK // 2 - 1) & quiet
    rel = np.where(allowed, rel, -np.inf)
    best = rel.reshape(ny, nx, -1).argmax(-1)
    bestv = rel.reshape(ny, nx, -1).max(-1)
    cand = valid & (bestv >= FOREIGN_DB + 10 * np.log10(BLOCK))  # far above a typical bin (white noise level)
    for by, bx in zip(*np.nonzero(cand)):
        iso = _isolation(np.where(np.isfinite(rel[by, bx]), rel[by, bx], -200).astype(np.float32))
        k = best[by, bx]
        cand[by, bx] = iso[k // BLOCK, k % BLOCK] >= ISOLATION_DB
    agree = np.zeros_like(cand)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = np.roll(np.roll(best, dy, 0), dx, 1)
            nc = np.roll(np.roll(cand, dy, 0), dx, 1)
            agree |= nc & (np.abs(nb // BLOCK - best // BLOCK) <= 1) & (np.abs(nb % BLOCK - best % BLOCK) <= 1)
    # a region cut from another print has lost this page's screen as well
    res.foreign = cand & agree & (resid < -margin) & (res.strength < ABSENT_DB + FOREIGN_SLACK_DB)
    res.missing &= ~res.foreign
    # a lone block is chance (an edge, a moire beat); a pasted or retouched
    # region covers several overlapping blocks
    n, labels, stats, _ = cv.connectedComponentsWithStats((res.missing | res.foreign).astype(np.uint8), connectivity=8)
    keep = np.isin(labels, [k for k in range(1, n) if stats[k, cv.CC_STAT_AREA] >= MIN_BLOCKS])
    res.missing &= keep
    res.foreign &= keep
    return res
