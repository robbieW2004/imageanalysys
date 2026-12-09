"""Text line consistency: words that do not sit right in their line.

A word changed on a scanned or photographed document (a typed over amount,
a replaced name, a pasted date) is rarely placed with sub pixel accuracy and
rarely rendered with the same printer, toner and scanner blur as its
neighbours. Genuine text on one line shares a baseline, a direction, an ink
darkness and an edge sharpness; this module measures all four per word,
relative to the other words of its own line, and flags words that deviate
far more than the words of the same page deviate from each other (J. van
Beusekom, F. Shafait, T. M. Breuel, "Text-line examination for document
forgery detection", IJDAR 16, 2013).

Method: ink from a local threshold, characters as connected components,
lines by chaining components that overlap vertically and follow each other
closely, words by splitting lines at wide gaps. Each character's bottom is
measured to sub pixel precision from the grey levels of its lowest ink
pixels and the pixel below; a robust (Tukey) line fit through the bottoms
gives the baseline, which ignores descenders. Per word: median offset from
the baseline, slope of its own characters, ink darkness (paper minus ink
level, relative to paper) and edge sharpness (steepest grey level gradients
relative to the contrast). Every word is compared with the median of the
other words on its line; the spread of these differences over the whole page
sets the scale (median absolute deviation), so blur, noise and page curl
that affect all words alike raise no flags.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from gui.sherloq_app.core.glyphs import ink_mask

MIN_H, MAX_H = 7, 160
MIN_INK = 12
MIN_CHARS = 6  # characters a line needs
MIN_WORD_CHARS = 2
MIN_ON_LINE = 0.6  # share of characters on the baseline a text line needs
LINE_SD = 0.05  # their spread about it, relative to the height
WORD_GAP = 0.45  # gap between words, relative to the line's character height
NEIGHBOURS = 2  # words on each side that form a word's reference
MAX_PASSES = 3
AROUND = 6  # nearest words (any line) that form a word's appearance reference
K = 6.0  # flag deviations beyond this many robust sd of the page
FLOORS = {"baseline": 0.5, "skew": 0.6, "darkness": 0.05, "sharpness": 0.08}  # px, degrees, fractions
FEATURES = ("baseline", "skew", "darkness", "sharpness")
LABELS = {"baseline": "baseline offset", "skew": "tilt", "darkness": "ink darkness", "sharpness": "edge sharpness"}
UNITS = {"baseline": "px", "skew": "°", "darkness": "", "sharpness": ""}


@dataclass
class Char:
    box: tuple[int, int, int, int]
    bottom: float  # sub pixel y of the bottom edge
    darkness: float  # (paper minus ink) / paper
    sharpness: float  # steepest gradients / (paper minus ink)
    descender: bool = False


@dataclass
class Word:
    chars: list[int]
    line: int
    box: tuple[int, int, int, int]
    values: dict[str, float] = field(default_factory=dict)  # deviation from the rest of the line
    scores: dict[str, float] = field(default_factory=dict)  # deviation / page scale

    def reasons(self, k: float = K) -> list[str]:
        out = []
        for f in FEATURES:
            if abs(self.scores.get(f, 0.0)) >= k and abs(self.values.get(f, 0.0)) >= FLOORS[f]:
                v = self.values[f]
                if f == "baseline":
                    out.append(f"{abs(v):.1f} px {'below' if v > 0 else 'above'} the baseline")
                elif f == "skew":
                    out.append(f"tilted {v:+.1f}° against its line")
                elif f == "darkness":
                    out.append(f"ink {'darker' if v > 0 else 'lighter'} by {abs(v) * 100:.0f}% of paper")
                else:
                    out.append(f"edges {'sharper' if v > 0 else 'softer'} by {abs(v) * 100:.0f}%")
        return out

    @property
    def flagged(self) -> bool:
        return bool(self.reasons())


@dataclass
class Line:
    chars: list[int]
    fit: np.ndarray  # baseline polynomial y(x - x0), highest power first
    height: float  # median character height
    x0: float  # centre of the fit
    words: list[int] = field(default_factory=list)


@dataclass
class TextLines:
    chars: list[Char]
    lines: list[Line]
    words: list[Word]
    scale: dict[str, float]  # robust sd of word deviations over the page
    notes: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> list[int]:
        return self.flags()

    def flags(self, k: float = K) -> list[int]:
        """Flagged words, most deviating first."""
        out = [i for i, w in enumerate(self.words) if w.reasons(k)]
        return sorted(out, key=lambda i: -max(abs(v) for v in self.words[i].scores.values()))

    def summary(self, k: float = K) -> str:
        if not self.lines:
            return "No text lines found (needs dark text on light paper, characters 7 to 160 px tall)."
        n = sum(1 for w in self.words if w.values)
        head = (
            f"{len(self.lines)} lines, {n} words compared. Genuine words deviate from their line by "
            f"{self.scale['baseline']:.2f} px in baseline, {self.scale['skew']:.2f}° in tilt, "
            f"{self.scale['darkness'] * 100:.1f}% in ink darkness and {self.scale['sharpness'] * 100:.1f}% in "
            f"edge sharpness (robust sd)."
        )
        f = self.flags(k)
        if not f:
            return head + " No word stands out."
        return head + f" {len(f)} word(s) deviate by more than {k:g} times that."


def _measure(g: np.ndarray, labels: np.ndarray, k: int, box) -> Char | None:
    x, y, w, h = box
    H, W = g.shape
    x0, y0, x1, y1 = max(x - 3, 0), max(y - 3, 0), min(x + w + 3, W), min(y + h + 3, H)
    region = g[y0:y1, x0:x1]
    mask = labels[y0:y1, x0:x1] == k
    if mask.sum() < MIN_INK or (~mask).sum() < 10:
        return None
    paper = float(np.percentile(region[~mask], 90))
    inklev = float(np.percentile(region[mask], 10))
    contrast = paper - inklev
    if contrast < 20 or paper <= 0:
        return None

    def cover(v):
        return np.clip((paper - v) / contrast, 0.0, 1.0)

    # sub pixel bottom: per column, the lowest ink row and the coverage of it and the row below
    rows = np.where(mask.any(0), mask.shape[0] - 1 - np.argmax(mask[::-1], 0), -1)
    lowest = rows.max()
    cols = np.nonzero(rows >= lowest - 1)[0]
    ys = []
    for c in cols:
        r = rows[c]
        below = region[r + 1, c] if r + 1 < region.shape[0] else paper
        ys.append(r - 0.5 + cover(region[r, c]) + cover(below))
    bottom = y0 + float(np.mean(ys))
    gy = cv.Sobel(region, cv.CV_32F, 0, 1, ksize=3) / 8
    gx = cv.Sobel(region, cv.CV_32F, 1, 0, ksize=3) / 8
    mag = np.hypot(gx, gy)[cv.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]
    top = np.sort(mag)[-max(3, mag.size // 5) :]
    return Char(box, bottom, contrast / paper, float(top.mean()) / contrast)


def _irls(x: np.ndarray, y: np.ndarray, degree: int, wts: np.ndarray, iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    coef = np.polyfit(x, y, degree, w=np.sqrt(wts))
    for _ in range(iters):
        r = y - np.polyval(coef, x)
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.3)
        u = r / (4.685 * s)
        new = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        if new.sum() < degree + 2 or np.count_nonzero(new) < degree + 2:
            break
        wts = new
        coef = np.polyfit(x, y, degree, w=np.sqrt(wts))
    return coef, wts


def _robust_fit(x: np.ndarray, y: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial fit with Tukey biweights, started from a Theil-Sen line so
    that a shifted word cannot pull the start (and a curved fit cannot bend
    to absorb it); returns coefficients and weights."""
    i, j = np.triu_indices(len(x), 1)
    if i.size > 20000:
        keep = np.random.default_rng(0).choice(i.size, 20000, replace=False)
        i, j = i[keep], j[keep]
    dx = x[j] - x[i]
    ok = np.abs(dx) > 1e-6
    slope = float(np.median((y[j] - y[i])[ok] / dx[ok])) if ok.any() else 0.0
    icpt = float(np.median(y - slope * x))
    r = y - (slope * x + icpt)
    s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.3)
    u = r / (4.685 * s)
    wts = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
    if np.count_nonzero(wts) < 3:
        wts = np.ones_like(y)
    coef, wts = _irls(x, y, 1, wts)
    if degree > 1:
        coef, wts = _irls(x, y, degree, wts)
    return coef, wts


def _group_lines(boxes: np.ndarray) -> list[list[int]]:
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(boxes[:, 0])
    b = boxes[order]
    right = b[:, 0] + b[:, 2]
    for a in range(n):
        xa, ya, wa, ha = b[a]
        # following components: start after this one's left edge, within a gap of 2.5 heights
        lo = a + 1
        hi = np.searchsorted(b[:, 0], right[a] + 2.5 * ha, side="right")
        if hi <= lo:
            continue
        c = b[lo:hi]
        overlap = np.minimum(ya + ha, c[:, 1] + c[:, 3]) - np.maximum(ya, c[:, 1])
        similar = (c[:, 3] > 0.5 * ha) & (c[:, 3] < 2.0 * ha)
        for j in np.nonzero((overlap >= 0.6 * np.minimum(ha, c[:, 3])) & similar)[0]:
            ra, rb = find(order[a]), find(order[lo + j])
            if ra != rb:
                parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [sorted(g, key=lambda i: boxes[i, 0]) for g in groups.values()]


def analyse(image: np.ndarray) -> TextLines:
    gray = (cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image).astype(np.float32)
    ink, inverted = ink_mask(gray)
    g = 255 - gray if inverted else gray
    n, labels, stats, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    chars: list[Char] = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if MIN_H <= h <= MAX_H and 1 <= w <= 3 * h and area >= MIN_INK:
            c = _measure(g, labels, k, (int(x), int(y), int(w), int(h)))
            if c is not None:
                chars.append(c)
    res = TextLines(chars, [], [], {f: 0.0 for f in FEATURES})
    if len(chars) < MIN_CHARS:
        return res
    boxes = np.array([c.box for c in chars])
    for group in _group_lines(boxes):
        if len(group) < MIN_CHARS:
            continue
        hs = np.array([chars[i].box[3] for i in group], float)
        cx = np.array([chars[i].box[0] + chars[i].box[2] / 2 for i in group], float)
        by = np.array([chars[i].bottom for i in group])
        span = cx.max() - cx.min()
        hmed = float(np.median(hs))
        if span < 4 * hmed:
            continue
        degree = 2 if span > 15 * hmed and len(group) >= 12 else 1
        x0 = cx.mean()
        coef, _ = _robust_fit(cx - x0, by, degree)
        # descenders hang below the baseline by a sizeable share of the height
        resid = by - np.polyval(coef, cx - x0)
        # printed text sits on its baseline: most bottoms within a few percent
        # of the height (texture chained into a "line" scatters)
        on = np.abs(resid) <= 0.12 * hmed
        if on.mean() < MIN_ON_LINE or 1.4826 * np.median(np.abs(resid[on])) > LINE_SD * hmed:
            continue
        for i, r in zip(group, resid):
            chars[i].descender = r > 0.12 * hmed
        line = Line(group, coef, hmed, x0)
        li = len(res.lines)
        res.lines.append(line)
        # words: split at gaps wider than WORD_GAP heights
        current = [group[0]]
        for a, b in zip(group, group[1:]):
            gap = chars[b].box[0] - (chars[a].box[0] + chars[a].box[2])
            if gap > WORD_GAP * hmed:
                line.words.append(len(res.words))
                res.words.append(_word(chars, current, li))
                current = []
            current.append(b)
        line.words.append(len(res.words))
        res.words.append(_word(chars, current, li))
    # single characters (fragments, punctuation, isolated digits) measure too noisily
    for line in res.lines:
        line.words = [i for i in line.words if len(res.words[i].chars) >= MIN_WORD_CHARS]
    _compare(res)
    return res


def _word(chars: list[Char], idx: list[int], line: int) -> Word:
    b = np.array([chars[i].box for i in idx])
    x0, y0 = b[:, 0].min(), b[:, 1].min()
    x1, y1 = (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
    return Word(list(idx), line, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)))


def _raw(res: TextLines, w: Word) -> dict[str, float]:
    line = res.lines[w.line]
    chars = [res.chars[i] for i in w.chars]
    base = [c for c in chars if not c.descender] or chars
    out = {}
    cx = np.array([c.box[0] + c.box[2] / 2 for c in base], float)
    r = np.array([c.bottom for c in base]) - np.polyval(line.fit, cx - line.x0)
    out["baseline"] = float(np.median(r))
    if len(base) >= 4 and cx.max() - cx.min() >= 2 * line.height:
        slope = np.polyfit(cx, r, 1)[0]
        out["skew"] = float(np.degrees(np.arctan(slope)))
        # the tilt's weight: slope times the characters' lever arm, in pixels
        # of baseline; its noise is the per character noise whatever the word's
        # length, so short words with noisy tilts are not over-scored
        out["skew_px"] = float(slope * np.sqrt(np.sum((cx - cx.mean()) ** 2)))
    out["darkness"] = float(np.median([c.darkness for c in chars]))
    out["sharpness"] = float(np.median([c.sharpness for c in chars]))
    return out


def _deviations(res: TextLines, raw: list[dict[str, float]], suspect: set[int]) -> None:
    for w in res.words:
        w.values = {}
    usable = [i for line in res.lines if len(line.words) >= 3 for i in line.words]
    if not usable:
        return
    centres = np.array([[_centre(res.words[i]), res.words[i].box[1] + res.words[i].box[3] / 2] for i in usable])
    heights = np.array([res.lines[res.words[i].line].height for i in usable])
    clean = np.array([i not in suspect for i in usable])
    for k, wi in enumerate(usable):
        w = res.words[wi]
        line = res.lines[w.line]
        pos = line.words.index(wi)
        # geometry: relative to the nearest words on each side of the same line
        # that are not suspect (page curl changes along a line, and a changed
        # word must not spoil its neighbours' reference)
        left = [o for o in line.words[:pos][::-1] if o not in suspect][:NEIGHBOURS]
        right = [o for o in line.words[pos + 1 :] if o not in suspect][:NEIGHBOURS]
        same_line = left + right
        if "skew" in raw[wi]:
            w.values["skew"] = raw[wi]["skew"]  # already relative to the baseline's direction
            w.values["skew_px"] = raw[wi]["skew_px"]
        if same_line:
            w.values["baseline"] = raw[wi]["baseline"] - float(np.median([raw[o]["baseline"] for o in same_line]))
        # appearance: relative to the nearest words around it, lines above and
        # below included (defocus and light change smoothly over the page, and
        # a word at the end of a line has no neighbours on one side)
        d = np.hypot(*((centres - centres[k]) / heights[k]).T)
        d[k] = np.inf
        d[~clean] = np.inf
        near = [usable[j] for j in np.argsort(d)[:AROUND] if np.isfinite(d[j])]
        if near:
            for f in ("darkness", "sharpness"):
                ref = float(np.median([raw[o][f] for o in near]))
                w.values[f] = (raw[wi][f] - ref) / ref if f == "sharpness" else raw[wi][f] - ref


def _centre(w: Word) -> float:
    return w.box[0] + w.box[2] / 2


def _score(res: TextLines) -> None:
    for f in FEATURES:
        v = np.array([w.values[f] for w in res.words if f in w.values])
        if v.size < 8:
            continue
        s = 1.4826 * float(np.median(np.abs(v - np.median(v))))
        res.scale[f] = s
        floor = FLOORS[f] / K  # a perfectly clean page must not make tiny deviations significant
        if f == "skew":  # scored by its weight in pixels (see _raw)
            vp = np.array([w.values["skew_px"] for w in res.words if "skew_px" in w.values])
            sp = max(1.4826 * float(np.median(np.abs(vp - np.median(vp)))), FLOORS["baseline"] / K)
            for w in res.words:
                w.scores[f] = w.values["skew_px"] / sp if "skew_px" in w.values else 0.0
            continue
        for w in res.words:
            w.scores[f] = w.values[f] / max(s, floor) if f in w.values else 0.0


def _compare(res: TextLines) -> None:
    raw = [_raw(res, w) for w in res.words]
    suspect: set[int] = set()
    for _ in range(MAX_PASSES):
        _deviations(res, raw, suspect)
        _score(res)
        # the worst word of each line beyond half the flag level leaves its
        # neighbours' references (one per line and pass: its neighbours only
        # looked odd because of it)
        added = False
        for line in res.lines:
            cand = [(max((abs(v) for v in res.words[i].scores.values()), default=0.0), i) for i in line.words if i not in suspect]
            if cand:
                worst, i = max(cand)
                if worst >= K / 2:
                    suspect.add(i)
                    added = True
        if not added:
            break
    _deviations(res, raw, suspect)
    _score(res)
    if sum(1 for w in res.words if w.values) < 8:
        res.notes.append("Too few words on lines of three or more words to set the page's own spread.")
