"""Steganalysis of palette images (GIF, 8 bit PNG, BMP with a colour table).

LSB tests on the decoded colours miss palette steganography: the hiding
tools change which palette entry a pixel points to, not the colour values.
EzStego, the classic example, sorts a copy of the palette so that neighbours
in the sorted order look alike (a short path through the RGB cube) and
writes message bits into the lowest bit of each pixel's position in that
order (A. Westfeld, A. Pfitzmann, "Attacks on steganographic systems",
Information Hiding 1999, LNCS 1768, describe EzStego and break it with the
chi square attack). Other tools use a palette sorted by luminance, or the
raw index. Each of these turns the image into a plane of positions whose
lowest bit can be tested exactly like a gray level image: sample pair
analysis, RS analysis and the chi square curve of LSB Steganalysis, here on
the position plane of three orders:

* luminance order;
* shortest colour path: a greedy nearest neighbour path through the palette
  colours from the darkest, an approximation of EzStego's sort (the exact
  path of a given tool may differ, and then its pairs are not all found);
* the palette index as stored (only for palette files).

The palette itself is also read: entries no pixel uses (room for hidden
bytes), text in the palette bytes, entries drawn in the same colour, and
whether its order is recognizable (by luminance, by frequency) or looks
random. A random order is what Gifshuffle (M. Kwan) leaves, which hides its
message in the permutation of the palette; some quantizers also produce
unordered palettes, so a random order alone proves nothing.

Images that are not palette files but have at most 256 colours are tested
with the colours sorted (luminance and path orders), since a palette image
saved as true colour keeps its colours.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kendalltau

from gui.sherloq_app.core import stego_lsb as SL

FLAG = 0.15  # both estimates above this on an order: possible embedding (clean dithered palettes reach about 0.11)
STRONG = 0.3
WEB_FLAG = 0.65  # fixed web palette: dithering between cube neighbours mimics embedding up to about 0.6
MIN_PIXELS = 4096
TEXT_RUN = 6  # printable bytes in a row that count as text in the palette


@dataclass
class PaletteSource:
    index: np.ndarray  # (h, w) entry per pixel
    palette: np.ndarray  # (n, 3) RGB
    kind: str  # "palette" (stored as such) or "few colours" (true colour with at most 256 colours)

    @property
    def counts(self) -> np.ndarray:
        return np.bincount(self.index.ravel(), minlength=len(self.palette))[: len(self.palette)]


@dataclass
class OrderResult:
    name: str
    plane: np.ndarray  # position of every pixel's colour in this order
    spa: float
    rs: float
    chi: np.ndarray
    block_map: np.ndarray
    threshold: float = FLAG

    @property
    def full(self) -> bool:
        """Every pair evened out over the whole image: one estimator saturates
        (the other can fail at full rate) and the chi square test passes throughout."""
        return max(self.spa, self.rs) >= 0.9 and self.sequential >= 0.98

    @property
    def rate(self) -> float:
        return max(self.spa, self.rs) if self.full else min(self.spa, self.rs)

    @property
    def flagged(self) -> bool:
        return self.full or self.rate >= self.threshold

    @property
    def sequential(self) -> float:
        return SL.sequential_extent(self.chi)


@dataclass
class PaletteReport:
    source: PaletteSource | None
    orders: list[OrderResult] = field(default_factory=list)
    unused: list[int] = field(default_factory=list)
    duplicates: list[list[int]] = field(default_factory=list)
    text: list[tuple[int, str]] = field(default_factory=list)  # (byte offset in the palette, text)
    order_note: str = ""
    random_order: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> list[OrderResult]:
        return [o for o in self.orders if o.flagged]

    @property
    def best(self) -> OrderResult | None:
        return max(self.orders, key=lambda o: o.rate) if self.orders else None

    def summary(self) -> str:
        if self.source is None:
            return "<b>Not a palette image</b>: the file has no colour table and more than 256 colours. " + " ".join(self.notes)
        src = self.source
        n = len(src.palette)
        used = int((src.counts > 0).sum())
        what = "a palette file" if src.kind == "palette" else "a true colour file with only %d colours" % n
        flagged = self.flagged
        if flagged:
            top = max(flagged, key=lambda o: o.rate)
            strong = top.rate >= STRONG
            head = (
                f"<b>{'Palette embedding found' if strong else 'Possible palette embedding'}</b>: in the {top.name} order "
                f"the lowest bit of the colour positions was rewritten at about {top.rate:.2f} bits per pixel "
                f"(about {int(top.rate * top.plane.size / 8):,} bytes)."
            )
            if 0.05 <= top.sequential < 0.98:
                head += f" The chi square curve stays high over the first {top.sequential * 100:.0f}%: a message written in row order ends there."
            head += " The extraction below reads that bit plane."
        else:
            head = (
                f"<b>No palette LSB embedding found</b> (every order below {self.orders[0].threshold if self.orders else FLAG:g} bits per pixel). A tool whose sort differs "
                "from these orders pairs other colours and is not covered."
            )
        rows = "".join(
            f"<tr><td>{o.name}</td><td align='right'>{o.spa:.3f}</td><td align='right'>{o.rs:.3f}</td>"
            f"<td align='right'>{o.sequential * 100:.0f}%</td></tr>"
            for o in self.orders
        )
        table = "<table cellspacing='6'><tr><th>Order</th><th>Sample pairs</th><th>RS</th><th>Chi square &gt; 0.5 over</th></tr>" + rows + "</table>"
        pal = [f"{what}: {n} palette entries, {used} used."]
        if self.unused and src.kind == "palette":
            pal.append(f"{len(self.unused)} entries are used by no pixel (room for {len(self.unused) * 3} hidden bytes).")
        if self.text:
            pal.append("<b>Text in the palette bytes</b>: " + "; ".join(f"at byte {o}: '{t}'" for o, t in self.text[:5]) + ".")
        if self.duplicates:
            pal.append(f"{len(self.duplicates)} group(s) of entries have the same colour (a second picture can hide in the index map: see Hidden Content).")
        if self.order_note:
            pal.append(self.order_note)
        return head + table + "<br>" + " ".join(pal) + "".join(f"<br><i>{x}</i>" for x in self.notes)


def load(path: str | None, fallback: np.ndarray | None = None) -> PaletteSource | None:
    """The palette and index map of a palette file, or the colours of a true
    colour image with at most 256 of them; None otherwise."""
    if path:
        try:
            from PIL import Image

            with Image.open(path) as im:
                if im.mode in ("P", "PA"):
                    idx = np.asarray(im.convert("P") if im.mode == "PA" else im).astype(np.int64)
                    raw = im.getpalette() or []
                    pal = np.asarray(raw, np.uint8).reshape(-1, 3)
                    if len(pal) == 0:
                        return None
                    if idx.max() >= len(pal):
                        pal = np.vstack([pal, np.zeros((idx.max() + 1 - len(pal), 3), np.uint8)])
                    return PaletteSource(idx, pal, "palette")
                rgb = np.asarray(im.convert("RGB"))
        except Exception:  # noqa: BLE001, unreadable: use the decoded image
            rgb = None
    else:
        rgb = None
    if rgb is None:
        if fallback is None:
            return None
        rgb = fallback[..., 2::-1] if fallback.ndim == 3 else np.dstack([fallback] * 3)
    flat = rgb.reshape(-1, 3)
    packed = (flat[:, 0].astype(np.int64) << 16) | (flat[:, 1].astype(np.int64) << 8) | flat[:, 2]
    uniq, inv = np.unique(packed, return_inverse=True)
    if len(uniq) > 256 or len(uniq) < 2:
        return None
    pal = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], -1).astype(np.uint8)
    return PaletteSource(inv.reshape(rgb.shape[:2]), pal, "few colours")


def luminance(pal: np.ndarray) -> np.ndarray:
    p = pal.astype(np.float64)
    return 0.299 * p[:, 0] + 0.587 * p[:, 1] + 0.114 * p[:, 2]


def luminance_order(pal: np.ndarray) -> np.ndarray:
    """Entries sorted by luminance (ties by index): position -> entry."""
    return np.argsort(luminance(pal), kind="stable")


def path_order(pal: np.ndarray) -> np.ndarray:
    """Greedy nearest neighbour path through the colours from the darkest."""
    p = pal.astype(np.float64)
    n = len(p)
    d = ((p[:, None] - p[None]) ** 2).sum(-1)
    left = np.ones(n, bool)
    cur = int(np.argmin(luminance(pal)))
    out = [cur]
    left[cur] = False
    for _ in range(n - 1):
        dd = np.where(left, d[cur], np.inf)
        cur = int(np.argmin(dd))
        out.append(cur)
        left[cur] = False
    return np.asarray(out)


def position_plane(index: np.ndarray, order: np.ndarray) -> np.ndarray:
    pos = np.empty(len(order), np.int64)
    pos[order] = np.arange(len(order))
    return pos[index].astype(np.uint8)


def palette_text(pal: np.ndarray, entries: list[int] | None = None) -> list[tuple[int, str]]:
    """Printable runs of at least TEXT_RUN bytes in the palette (or in the
    given entries, in order), with their byte offsets."""
    sel = np.arange(len(pal)) if entries is None else np.asarray(entries, int)
    if sel.size == 0:
        return []
    data = pal[sel].reshape(-1).tobytes()
    out, start = [], None
    for i, b in enumerate(data + b"\0"):
        if 0x20 <= b < 0x7F:
            if start is None:
                start = i
        else:
            if start is not None and i - start >= TEXT_RUN:
                run = data[start:i]
                if len(set(run)) >= 4:  # not a gray ramp such as 'AAA...'
                    out.append((int(sel[start // 3] * 3 + start % 3), run.decode("ascii")))
            start = None
    return out


def describe_order(src: PaletteSource) -> tuple[str, bool]:
    """A sentence on the palette order and whether it looks random."""
    counts = src.counts
    used = np.flatnonzero(counts)
    if src.kind != "palette" or len(used) < 16:
        return "", False
    pos = np.arange(len(used))
    tl = kendalltau(pos, luminance(src.palette)[used])[0]
    tf = kendalltau(pos, -counts[used])[0]
    p = src.palette[used].astype(np.float64)
    adj = np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
    rng = np.random.default_rng(0)
    rnd = np.array([np.linalg.norm(np.diff(p[rng.permutation(len(p))], axis=0), axis=1).mean() for _ in range(200)])
    z = (rnd.mean() - adj) / max(rnd.std(), 1e-9)
    if abs(tl) >= 0.5:
        return f"The palette is ordered by luminance (Kendall tau {tl:+.2f}).", False
    if abs(tf) >= 0.5:
        return f"The palette is ordered by frequency of use (Kendall tau {tf:+.2f}).", False
    if z >= 4:
        return f"Neighbouring palette entries are similar colours (closer than in {z:.0f} sd of random orders): a sorted palette.", False
    return (
        "The palette order looks random (not by luminance, frequency or colour similarity). Gifshuffle hides its message "
        "in such a permutation of the palette; some quantizers (maximum coverage) also leave unordered palettes.",
        True,
    )


def analyse(path: str | None, fallback: np.ndarray | None = None, block: int = SL.BLOCK) -> PaletteReport:
    src = load(path, fallback)
    if src is None:
        return PaletteReport(None)
    rep = PaletteReport(src)
    if src.index.size < MIN_PIXELS:
        rep.notes.append("Too few pixels for the statistics.")
        return rep
    pal = src.palette
    counts = src.counts
    if src.kind == "palette":
        rep.unused = [int(i) for i in np.flatnonzero(counts == 0)]
    packed = (pal[:, 0].astype(np.int64) << 16) | (pal[:, 1].astype(np.int64) << 8) | pal[:, 2]
    groups: dict[int, list[int]] = {}
    for i in np.flatnonzero(counts):
        groups.setdefault(int(packed[i]), []).append(int(i))
    rep.duplicates = [g for g in groups.values() if len(g) > 1]
    if src.kind == "palette":
        rep.text = palette_text(pal) or palette_text(pal, rep.unused)
    rep.order_note, rep.random_order = describe_order(src)

    threshold = FLAG
    levels = np.isin(pal[counts > 0], np.arange(0, 256, 51)).all(1).mean() if counts.any() else 0
    if levels >= 0.9 and (counts > 0).sum() >= 16:
        threshold = WEB_FLAG
        rep.notes.append(
            f"The palette is the fixed web palette (6 levels per channel): dithering between neighbouring cube colours "
            f"looks like embedding, so only rates above {WEB_FLAG:g} (or a full chi square curve) count."
        )
    orders = [("luminance", luminance_order(pal)), ("shortest colour path", path_order(pal))]
    if src.kind == "palette":
        orders.append(("palette index", np.arange(len(pal))))
    if len(pal) > 256:
        rep.notes.append("More than 256 entries: positions above 255 are folded.")
    for name, order in orders:
        plane = position_plane(src.index, order)
        rep.orders.append(OrderResult(name, plane, SL.spa(plane), SL.rs(plane), SL.chi_square_curve(plane), SL.spa_map(plane, block), threshold))
    return rep
