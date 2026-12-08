"""Read bit streams hidden in pixel bits and recognize what they hold.

Simple hiding tools write a message into the lowest bit (or two) of the
pixels, channel by channel, row by row. Without the tool or its settings the
message can still be read by trying the usual layouts: which bit planes,
which channels in which order, row or column order, and whether the first
bit of each byte is its most or least significant one. Each candidate stream
is checked for a known file signature (PNG, ZIP, PDF and others), readable
text, or a length header followed by either; natural image noise gives none
of these. Encrypted messages look like noise and are not recognized (their
presence is what LSB Steganalysis estimates)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gui.sherloq_app.core.signatures import entropy, file_end, identify, looks_like_text, printable_run

PREVIEW = 4096  # bytes checked per layout
BITS = {"b1": (0,), "b2": (1,), "b1+b2": (1, 0)}  # planes read per sample, first one first


@dataclass(frozen=True)
class Layout:
    channels: str  # e.g. "RGB" or "B": the order samples are read within a pixel
    bits: str  # key of BITS
    order: str  # "rows" or "columns"
    msb_first: bool

    @property
    def label(self) -> str:
        return f"{self.bits} {self.channels} {self.order} {'MSB' if self.msb_first else 'LSB'} first"


@dataclass
class Candidate:
    layout: Layout
    kind: str
    score: float
    head: bytes  # the first PREVIEW bytes
    start: int = 0  # where the payload starts in the stream (after a length header)
    length: int | None = None  # payload length from a length header

    @property
    def preview(self) -> str:
        body = self.head[self.start : self.start + 200]
        return "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in body)


def load_planes(path: str | None, fallback: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Named 8 bit sample planes in the file's own order (R, G, B, A, a gray
    level or palette indices), read with Pillow so alpha and palettes stay as
    stored; ``fallback`` (BGR or gray) when the file cannot be read."""
    if path:
        try:
            from PIL import Image

            with Image.open(path) as im:
                mode = im.mode
                if mode in ("1", "L", "P", "RGB", "RGBA", "LA", "PA"):
                    a = np.asarray(im if mode != "1" else im.convert("L"))
                    names = {"1": "L", "L": "L", "P": "P", "RGB": "RGB", "RGBA": "RGBA", "LA": "LA", "PA": "PA"}[mode]
                    names = names.replace("L", "Y").replace("P", "I")  # Y = gray level, I = palette index
                    if a.ndim == 2:
                        return {names[0]: a}
                    return {n: a[:, :, i] for i, n in enumerate(names)}
                if mode in ("I;16", "I;16B", "I"):
                    return {"Y": (np.asarray(im).astype(np.uint32) & 0xFF).astype(np.uint8)}
                rgb = np.asarray(im.convert("RGBA" if "A" in mode else "RGB"))
                return {n: rgb[:, :, i] for i, n in enumerate("RGBA"[: rgb.shape[2]])}
        except Exception:  # noqa: BLE001, unreadable: use the decoded image
            pass
    if fallback is None:
        return {}
    if fallback.ndim == 2:
        return {"Y": fallback}
    names = "BGRA"[: fallback.shape[2]]
    return {n: fallback[:, :, i] for i, n in enumerate(names)}


def layouts(planes: dict[str, np.ndarray]) -> list[Layout]:
    names = list(planes)
    sets = [n for n in names]
    color = "".join(n for n in "RGB" if n in names)
    if len(color) == 3:
        sets += ["RGB", "BGR"]
        if "A" in names:
            sets += ["RGBA", "ARGB"]
    elif len(names) > 1:
        sets.append("".join(names))
    out = []
    for ch in sets:
        for bits in BITS:
            for order in ("rows", "columns"):
                for msb in (True, False):
                    out.append(Layout(ch, bits, order, msb))
    return out


def extract(planes: dict[str, np.ndarray], layout: Layout, max_bytes: int | None = None) -> bytes:
    """The byte stream a layout reads (all of it, or the first ``max_bytes``)."""
    chans = [planes[c] for c in layout.channels]
    h, w = chans[0].shape
    planes_read = BITS[layout.bits]
    per_pixel = len(chans) * len(planes_read)
    total_bits = h * w * per_pixel
    need = total_bits if max_bytes is None else min(total_bits, max_bytes * 8)
    pixels = -(-need // per_pixel)
    if layout.order == "rows":
        rows = min(h, -(-pixels // w))
        samples = np.stack([c[:rows] for c in chans], -1).reshape(-1)
    else:
        cols = min(w, -(-pixels // h))
        samples = np.stack([c[:, :cols].T for c in chans], -1).reshape(-1)
    samples = samples[: pixels * len(chans)]
    bits = np.stack([(samples >> b) & 1 for b in planes_read], -1).reshape(-1)[:need]
    bits = bits[: len(bits) // 8 * 8].astype(np.uint8)
    return np.packbits(bits, bitorder="big" if layout.msb_first else "little").tobytes()


def _classify(head: bytes, capacity: int) -> tuple[str, float, int, int | None]:
    """(kind, score, payload start, payload length) of a stream's first bytes."""
    if len(set(head[:256])) <= 2:
        return "", 0.0, 0, None
    # a file signature at the start, or after a 4 byte length header
    for start in (0, 4):
        sig = identify(head, start)
        if sig is not None and (sig.strong or start == 0):
            length = None
            if start == 4:
                for order in ("big", "little"):
                    n = int.from_bytes(head[:4], order)
                    if 0 < n <= capacity:
                        length = n
            return f"{sig.name} (.{sig.ext})" + (" after a length header" if start else ""), 100.0 if sig.strong else 60.0, start, length
    # text, maybe after a length header (binary 4 bytes, or digits and a separator)
    for start in (0, 4, 2):
        if looks_like_text(head[start:], 12):
            run = printable_run(head, start)
            length = None
            if start:
                for order in ("big", "little"):
                    n = int.from_bytes(head[:start], order)
                    if 0 < n <= capacity:
                        length = n
            return "text" + (" after a length header" if start else ""), min(90.0, 30 + run / 4), start, length
    return "", 0.0, 0, None


def search(planes: dict[str, np.ndarray], preview: int = PREVIEW) -> list[Candidate]:
    """Every layout whose stream starts with a recognizable file or text, best first."""
    found = []
    for lay in layouts(planes):
        head = extract(planes, lay, preview)
        capacity = capacity_bytes(planes, lay)
        kind, score, start, length = _classify(head, capacity)
        if score > 0:
            found.append(Candidate(lay, kind, score, head, start, length))
    found.sort(key=lambda c: -c.score)
    return found


def capacity_bytes(planes: dict[str, np.ndarray], layout: Layout) -> int:
    h, w = planes[layout.channels[0]].shape
    return h * w * len(layout.channels) * len(BITS[layout.bits]) // 8


def payload(planes: dict[str, np.ndarray], cand: Candidate) -> bytes:
    """The candidate's whole payload: up to its length header when it has one,
    else the full stream (trailing noise included)."""
    data = extract(planes, cand.layout)
    body = data[cand.start :]
    if cand.length is not None:
        return body[: cand.length]
    if cand.kind.startswith("text"):
        return body[: printable_run(body)]
    sig = identify(body)
    end = file_end(body, 0, sig) if sig else None
    return body[:end] if end else body


def describe(cand: Candidate) -> str:
    body = cand.head[cand.start :]
    if cand.length is not None:
        body = body[: cand.length]
    elif cand.kind.startswith("text"):
        body = body[: printable_run(body)]
    ent = entropy(body)
    extra = f", {cand.length:,} bytes by its header" if cand.length else ""
    return f"{cand.layout.label}: {cand.kind}{extra}, entropy {ent:.2f} bits per byte"
