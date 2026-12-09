"""Glyph clones: characters copied within a scanned or photographed document.

Editing a figure on an invoice, a bank statement or a certificate is most
often done by copying digits or letters from elsewhere on the same page,
because they then match font, size, colour and blur. On a scan or a photo
every genuine character carries its own sensor and paper noise, and its own
sub pixel position on the sampling grid, so two genuine instances of the same
character never match exactly. A copy differs from its source only by what
happened after pasting (one recompression), far less. This is copy-move
detection (V. Christlein et al., "An evaluation of popular copy-move forgery
detection approaches", IEEE TIFS 7(6), 2012) specialised to the small,
repeated, look-alike elements that block and keypoint methods miss.

Method: dark-on-light ink is separated with a local threshold, characters
are the connected components (convex blobs and straight bars are dropped:
smooth edges and rules match each other by nature), and components of nearly
the same size are compared pairwise (every pair, each within a one pixel
shift) after removing their mean brightness. The baseline is the page
itself: what the closest genuine repeats differ by (the 1st percentile of
every character's distance to its most similar other character, i.e. repeats
that happened to land on the same sub pixel phase). Pairs well below that
baseline are clones.

Not applicable to born-digital documents (PDF renderings, screenshots): there
identical characters are legitimately identical. The tool says so when the
closest genuine repeats are too similar to tell copies apart.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

MIN_H, MAX_H = 7, 160  # character height range, pixels
MIN_INK = 15  # ink pixels per character
PAD = 1  # context around each character box; small, so that a pasted character's own patch covers it
SHIFT = 1
MAX_SOLIDITY = 0.85  # ink area / convex hull area above this: a blob or a bar, not a character
MIN_HOLE = 0.04  # enclosed counter area / hull area that marks a character regardless of solidity
MIN_CONTRAST = 12.0  # grey level sd a character patch needs: flat or clipped blobs match trivially
THRESHOLD = 0.7  # clone when the RMS difference is below this share of the closest genuine repeats
BASE_PERCENTILE = 1.0  # the closest genuine repeats: this percentile of nearest neighbour distances
MIN_GENUINE = 1.5  # genuine repeats closer than this (grey levels RMS): born digital, the test does not apply
MAX_BUCKET = 1500  # compare at most this many characters of one size (most frequent shapes)


@dataclass
class Glyph:
    box: tuple[int, int, int, int]  # x, y, w, h
    ink: int


@dataclass
class Clone:
    a: int  # glyph indices
    b: int
    ratio: float  # RMS difference / closest genuine repeats on the page
    shift: tuple[int, int]


@dataclass
class GlyphClones:
    glyphs: list[Glyph]
    clones: list[Clone]
    noise: float  # page noise sd on blank paper (after any compression), grey levels
    compared: int  # pairs compared
    inverted: bool  # light text on dark ground
    notes: list[str] = field(default_factory=list)
    genuine: float = 0.0  # RMS difference of the closest genuine repeats (low percentile of nearest neighbours)
    nearest: np.ndarray | None = None  # per character, RMS difference to its most similar other one

    @property
    def applicable(self) -> bool:
        return self.genuine >= MIN_GENUINE

    def groups(self) -> list[list[int]]:
        """Connected sets of cloned glyphs (one source and its copies)."""
        parent = {}

        def find(i):
            while parent.get(i, i) != i:
                i = parent[i]
            return i

        for c in self.clones:
            ra, rb = find(c.a), find(c.b)
            if ra != rb:
                parent[ra] = rb
        out: dict[int, list[int]] = {}
        for c in self.clones:
            for i in (c.a, c.b):
                out.setdefault(find(i), [])
                if i not in out[find(i)]:
                    out[find(i)].append(i)
        return sorted((sorted(g) for g in out.values()), key=len, reverse=True)

    def summary(self) -> str:
        head = (
            f"{len(self.glyphs)} characters, {self.compared} pairs compared; genuine repeats differ by "
            f"{self.genuine:.1f} grey levels RMS (paper noise {self.noise:.1f})."
        )
        if not self.applicable:
            return head + (
                " The page is too clean to tell copies from genuine repeats (born-digital, denoised or heavily "
                "compressed): identical characters prove nothing here."
            )
        if not self.clones:
            return head + " No character is a copy of another."
        g = self.groups()
        return head + f" {len(self.clones)} cloned pair(s) in {len(g)} group(s): characters that match down to the noise."


def _gray(image: np.ndarray) -> np.ndarray:
    return (cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image).astype(np.float32)


def page_noise(gray: np.ndarray, ink: np.ndarray) -> float:
    """Noise sd on the blank paper, from a 3x3 Laplacian-type residual
    (J. Immerkaer, CVIU 1996) far from any ink."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv.filter2D(gray, cv.CV_32F, kernel)
    far = cv.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    vals = r[far]
    if vals.size < 1000:
        vals = r.ravel()
    # sd of the residual is 6 sigma for white noise; robust spread via MAD
    return float(1.4826 * np.median(np.abs(vals - np.median(vals))) / 6.0)


def ink_mask(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Ink pixels from a local threshold; light text on a dark ground is inverted first."""
    inverted = float(np.median(gray)) < 110
    g = 255 - gray if inverted else gray
    u8 = np.clip(g, 0, 255).astype(np.uint8)
    return cv.adaptiveThreshold(u8, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 12) > 0, inverted


def find_glyphs(gray: np.ndarray) -> tuple[list[Glyph], np.ndarray, bool]:
    ink, inverted = ink_mask(gray)
    n, labels, stats, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    glyphs = []
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (MIN_H <= h <= MAX_H and 2 <= w <= 2 * MAX_H and area >= MIN_INK and area < 0.9 * w * h):
            continue
        patch = gray[y : y + h, x : x + w]
        if patch.std() < MIN_CONTRAST or np.mean((patch <= 1) | (patch >= 254)) >= 0.2:
            continue
        # convex blobs and straight bars (smooth shading, edges, rules) match
        # each other by nature wherever noise is low: keep character-like shapes
        mask = (labels[y : y + h, x : x + w] == k).astype(np.uint8)
        contours, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        hull = cv.contourArea(cv.convexHull(np.vstack(contours)))
        if hull <= 0:
            continue
        # an enclosed counter (0, 6, 8, 9, a, e, o) makes a character whatever its solidity
        holes = sum(cv.contourArea(c) for c, hr in zip(contours, hierarchy[0]) if hr[3] >= 0)
        if area / hull > MAX_SOLIDITY and holes < MIN_HOLE * hull:
            continue
        glyphs.append(Glyph((int(x), int(y), int(w), int(h)), int(area)))
    return glyphs, ink, inverted


def _patches(gray: np.ndarray, glyphs: list[Glyph], idx: list[int], size: tuple[int, int], dx: int, dy: int) -> np.ndarray:
    H, W = gray.shape
    h, w = size
    out = np.empty((len(idx), h * w), np.float32)
    padded = cv.copyMakeBorder(gray, PAD + SHIFT, PAD + SHIFT + h, PAD + SHIFT, PAD + SHIFT + w, cv.BORDER_REPLICATE)
    for k, i in enumerate(idx):
        x, y = glyphs[i].box[:2]
        y0, x0 = y + dy + PAD + SHIFT, x + dx + PAD + SHIFT  # padded coordinates of (x + dx, y + dy)
        p = padded[y0 : y0 + h, x0 : x0 + w]
        out[k] = (p - p.mean()).ravel()
    return out


def analyse(image: np.ndarray, threshold: float = THRESHOLD) -> GlyphClones:
    gray = _gray(image)
    glyphs, ink, inverted = find_glyphs(gray)
    noise = page_noise(gray, ink)
    res = GlyphClones(glyphs, [], noise, 0, inverted)
    if len(glyphs) < 2:
        return res
    # buckets of near equal size: 2 pixel bins of height and width
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, gl in enumerate(glyphs):
        buckets.setdefault((gl.box[3] // 2, gl.box[2] // 2), []).append(i)
    for key in list(buckets):
        if len(buckets[key]) > MAX_BUCKET:
            res.notes.append(f"{len(buckets[key]) - MAX_BUCKET} characters of one size were skipped (more than {MAX_BUCKET}).")
            buckets[key] = buckets[key][:MAX_BUCKET]
    tables = []  # (indices P, indices Q, RMS distance matrix over the best shift, best shift index)
    nearest = np.full(len(glyphs), np.inf)
    # a pasted character's box can come out a pixel larger or smaller than its
    # source (the local threshold sees other surroundings): compare each size
    # bin with itself and with the next bins in height and width
    for (hb, wb), P in buckets.items():
        for dh, dw in ((0, 0), (0, 1), (1, 0), (1, 1), (1, -1)):
            Q = buckets.get((hb + dh, wb + dw))
            if Q is None or (dh == 0 and dw == 0 and len(P) < 2):
                continue
            same = dh == 0 and dw == 0
            union = P + ([] if same else Q)
            # the smallest box of both bins: larger ones would take in neighbouring characters
            h = min(glyphs[i].box[3] for i in union) + 2 * PAD
            w = min(glyphs[i].box[2] for i in union) + 2 * PAD
            A = _patches(gray, glyphs, P, (h, w), -PAD, -PAD)
            na = (A * A).sum(1)
            res.compared += len(P) * (len(P) - 1) // 2 if same else len(P) * len(Q)
            D = np.full((len(P), len(Q)), np.inf, np.float32)
            S = np.zeros((len(P), len(Q)), np.int8)
            k = 0
            for sy in range(-SHIFT, SHIFT + 1):
                for sx in range(-SHIFT, SHIFT + 1):
                    B = _patches(gray, glyphs, Q, (h, w), -PAD + sx, -PAD + sy)
                    nb = (B * B).sum(1)
                    d = np.sqrt(np.maximum(na[:, None] + nb[None, :] - 2 * A @ B.T, 0) / (h * w))
                    better = d < D
                    D[better] = d[better]
                    S[better] = k
                    k += 1
            bp = np.array([glyphs[i].box for i in P])
            bq = np.array([glyphs[i].box for i in Q])
            overlap = (np.abs(bp[:, None, 0] - bq[None, :, 0]) < np.maximum(bp[:, None, 2], bq[None, :, 2])) & (
                np.abs(bp[:, None, 1] - bq[None, :, 1]) < np.maximum(bp[:, None, 3], bq[None, :, 3])
            )
            D[overlap] = np.inf
            if same:
                D[np.tril_indices(len(P))] = np.inf
            np.minimum.at(nearest, P, D.min(1))
            np.minimum.at(nearest, Q, D.min(0))
            tables.append((P, Q, D, S))
    finite = nearest[np.isfinite(nearest)]
    if finite.size < 10:
        res.notes.append("Too few characters of a common size to compare.")
        return res
    # what genuine repeats of a character differ by on this page: a low
    # percentile of each character's distance to its most similar other one
    # (repeats rendered at the same sub-pixel phase differ only by noise)
    res.genuine = float(np.percentile(finite, BASE_PERCENTILE))
    res.nearest = nearest
    if not res.applicable:
        return res
    shifts = [(dx, dy) for dy in range(-SHIFT, SHIFT + 1) for dx in range(-SHIFT, SHIFT + 1)]
    for P, Q, D, S in tables:
        ii, jj = np.nonzero(D < threshold * res.genuine)
        for a, b in zip(ii, jj):
            res.clones.append(Clone(P[a], Q[b], float(D[a, b] / res.genuine), shifts[S[a, b]]))
    res.clones.sort(key=lambda c: c.ratio)
    return res
