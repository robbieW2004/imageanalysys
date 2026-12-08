"""Content hidden in plain sight: there, but not visible on screen.

* Near identical colours: text drawn one or two levels away from its
  background is invisible, yet every exact value differs. A random colour
  map gives every distinct value its own random colour and shows it at once
  (the "random colour map" of Stegsolve style tools); faint marks on flat
  backgrounds are also found automatically.
* Under transparency: pixels with alpha 0 are not drawn, but their colour
  values are stored and can hold a whole picture.
* Palette tricks: two palette entries with the same (or nearly the same)
  colour draw identically, but the indices can spell out a second image.
* Rows below the declared PNG height (found by Hidden Data) are shown by
  decoding the file with its true height.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

FAINT = 3  # largest level difference that counts as faint
TILE = 32


@dataclass
class Source:
    """The file as stored: colour (BGR), alpha, palette indices and palette."""

    bgr: np.ndarray
    alpha: np.ndarray | None = None
    index: np.ndarray | None = None
    palette: np.ndarray | None = None  # (n, 3) RGB
    mode: str = ""


def load(path: str | None, fallback: np.ndarray) -> Source:
    if path:
        try:
            from PIL import Image

            with Image.open(path) as im:
                mode = im.mode
                if mode == "P":
                    index = np.asarray(im)
                    pal = np.asarray(im.getpalette() or [], np.uint8).reshape(-1, 3)
                    rgba = np.asarray(im.convert("RGBA"))
                    alpha = rgba[:, :, 3] if "transparency" in im.info else None
                    return Source(cv.cvtColor(rgba[:, :, :3], cv.COLOR_RGB2BGR), alpha, index, pal, mode)
                if mode in ("RGBA", "LA", "PA") or (mode == "RGB" and "transparency" in im.info):
                    rgba = np.asarray(im.convert("RGBA"))
                    return Source(cv.cvtColor(rgba[:, :, :3], cv.COLOR_RGB2BGR), rgba[:, :, 3], mode=mode)
                if fallback is None:
                    return Source(cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR), mode=mode)
        except Exception:  # noqa: BLE001, fall back to the decoded image
            if fallback is None:
                raise
    bgr = fallback if fallback.ndim == 3 else cv.cvtColor(fallback, cv.COLOR_GRAY2BGR)
    return Source(bgr[:, :, :3])


def _hash_colors(values: np.ndarray, seed: int) -> np.ndarray:
    """A fixed pseudo random BGR colour per distinct integer value."""
    v = values.astype(np.uint64) + np.uint64(seed * 0x9E3779B9 + 1)
    v = (v ^ (v >> np.uint64(15))) * np.uint64(0x2C1B3C6D)
    v = (v ^ (v >> np.uint64(12))) * np.uint64(0x297A2D39)
    v ^= v >> np.uint64(15)
    out = np.empty(values.shape + (3,), np.uint8)
    for i in range(3):
        out[..., i] = ((v >> np.uint64(8 * i)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def random_colors(src: Source, channel: str = "all", seed: int = 0) -> np.ndarray:
    """Every distinct value (of one channel, the palette index, or the full
    colour) gets its own random colour."""
    b = src.bgr
    if channel == "all":
        packed = (b[:, :, 2].astype(np.uint32) << 16) | (b[:, :, 1].astype(np.uint32) << 8) | b[:, :, 0]
        if src.alpha is not None:
            packed |= src.alpha.astype(np.uint32) << 24
        values = packed
    elif channel == "index" and src.index is not None:
        values = src.index
    elif channel == "alpha" and src.alpha is not None:
        values = src.alpha
    else:
        values = b[:, :, {"blue": 0, "green": 1, "red": 2}.get(channel, 1)]
    if values.dtype == np.uint8 or (src.index is not None and values is src.index):
        lut = _hash_colors(np.arange(256), seed)
        return lut[values]
    return _hash_colors(values, seed)


def equalized(src: Source) -> np.ndarray:
    """Each channel stretched by histogram equalization."""
    return cv.merge([cv.equalizeHist(np.ascontiguousarray(src.bgr[:, :, i])) for i in range(3)])


def under_alpha(src: Source) -> np.ndarray | None:
    """The stored colours with transparency ignored; transparent pixels framed
    by a magenta outline. None without an alpha channel."""
    if src.alpha is None:
        return None
    out = src.bgr.copy()
    clear = (src.alpha == 0).astype(np.uint8)
    edge = cv.morphologyEx(clear, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    out[edge] = (255, 0, 255)
    return out


def amplified(src: Source, gain: float = 40.0) -> np.ndarray:
    """Small departures from the local median, amplified (gray)."""
    g = cv.cvtColor(src.bgr, cv.COLOR_BGR2GRAY)
    d = g.astype(np.int16) - cv.medianBlur(g, 5).astype(np.int16)
    return np.clip(128 + d * gain, 0, 255).astype(np.uint8)


@dataclass
class VisualReport:
    findings: list[str] = field(default_factory=list)
    faint_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    duplicate_entries: list[tuple[int, ...]] = field(default_factory=list)
    alpha_hidden: int = 0

    def summary(self) -> str:
        if not self.findings:
            return (
                "<b>Nothing hidden in plain sight found</b>: no faint marks on flat areas, no colour under transparent "
                "pixels, no duplicate palette colours. Look through the views anyway: the checks only cover flat "
                "backgrounds."
            )
        return "<br>".join(self.findings)


def faint_marks(src: Source) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, w, h) of shapes drawn a constant 1 to FAINT levels off an
    exactly uniform background (natural smooth areas have noise of both signs
    and are not uniform, so they do not count)."""
    h, w = src.bgr.shape[:2]
    rows, cols = h // TILE, w // TILE
    if rows == 0 or cols == 0:
        return []
    mask = np.zeros((h, w), np.uint8)
    for c in range(3):
        plane = src.bgr[: rows * TILE, : cols * TILE, c]
        tiles = plane.reshape(rows, TILE, cols, TILE).transpose(0, 2, 1, 3).reshape(rows * cols, -1)
        mode = np.array([np.bincount(t, minlength=256).argmax() for t in tiles], np.int16)
        diff = tiles.astype(np.int16) - mode[:, None]
        far = (np.abs(diff) > FAINT).mean(1)
        offsets = np.stack([(diff == d).sum(1) for d in (-3, -2, -1, 1, 2, 3)], 1)
        faint_n = offsets.sum(1)
        best = offsets.argmax(1)
        single = offsets.max(1) >= 0.9 * np.maximum(faint_n, 1)
        # near 0 or 255 clipping leaves noise of one sign only: not a uniform background
        unclipped = (mode > FAINT) & (mode < 255 - FAINT)
        good = (far <= 0.02) & single & (faint_n >= 8) & ((diff == 0).mean(1) >= 0.5) & unclipped
        target = np.array([-3, -2, -1, 1, 2, 3])[best]
        faint = good[:, None] & (diff == target[:, None])
        m = faint.reshape(rows, cols, TILE, TILE).transpose(0, 2, 1, 3).reshape(rows * TILE, cols * TILE)
        mask[: rows * TILE, : cols * TILE] |= m.astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _lab, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, 4] >= 20]
    if sum(int(stats[i, 4]) for i in keep) < 60:
        return []
    return [tuple(int(v) for v in stats[i, :4]) for i in keep]


def analyse(src: Source) -> VisualReport:
    r = VisualReport()
    boxes = faint_marks(src)
    if boxes:
        r.faint_boxes = boxes
        r.findings.append(
            f"<b>Faint marks on flat background</b>: {len(boxes)} shape(s) drawn within {FAINT} levels of their "
            "surroundings, invisible on screen. See the random colour map or amplified view."
        )
    if src.alpha is not None:
        clear = src.alpha == 0
        n = int(clear.sum())
        if n:
            colors = src.bgr[clear]
            distinct = len(np.unique(colors.view(np.dtype((np.void, 3))))) if n else 0
            if distinct > 16 and float(colors.std()) > 4:
                r.alpha_hidden = n
                r.findings.append(
                    f"<b>Colour stored under transparency</b>: {n:,} fully transparent pixels hold {distinct:,} distinct "
                    "colours. Editors usually leave them black or a single colour; a picture there is hidden. "
                    "See the 'Ignore transparency' view."
                )
            elif distinct > 1:
                r.findings.append(f"{n:,} transparent pixels hold {distinct} colours (edge bleeding, usually harmless).")
    if src.palette is not None and src.index is not None:
        used = np.bincount(src.index.ravel(), minlength=len(src.palette))[: len(src.palette)] > 0
        pal = src.palette.astype(np.int16)
        groups = []
        seen = set()
        idx = np.flatnonzero(used)
        for i in idx:
            if i in seen:
                continue
            close = [j for j in idx if j != i and j not in seen and (pal[j] == pal[i]).all()]
            if close:
                g = (int(i), *map(int, close))
                groups.append(g)
                seen.update(g)
        if groups:
            r.duplicate_entries = groups
            r.findings.append(
                f"<b>Palette entries that look the same</b>: {len(groups)} group(s) of used indices draw exactly the same "
                f"colour, e.g. {groups[0]}. The index map can hold a second picture; see the 'Palette index' colour map."
            )
    return r
