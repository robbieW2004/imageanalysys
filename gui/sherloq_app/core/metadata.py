"""Small EXIF helpers that need no external tools.

``exif_thumbnail`` walks the TIFF structure inside a JPEG's APP1 Exif segment
to the second image file directory (IFD1), which holds the embedded preview.
Pillow does not expose it for JPEG files.

``compare_thumbnail`` checks whether the embedded preview still shows the
main image. Cameras write the preview at capture; many editors change the
main image but keep the old preview, so a preview that shows different
content (or a different crop) is strong evidence that the image was edited.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}


def _app1_exif(data: bytes) -> bytes | None:
    if not data.startswith(b"\xff\xd8"):
        return None
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker in (0xDA, 0xD9):  # image data starts: no more metadata
            return None
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        payload = data[pos + 4 : pos + 2 + length]
        if marker == 0xE1 and payload.startswith(b"Exif\x00\x00"):
            return payload[6:]
        pos += 2 + length
    return None


def _ifd(tiff: bytes, offset: int, order: str) -> tuple[dict[int, tuple[int, int, int]], int]:
    """Entries {tag: (type, count, value_or_offset)} and the next IFD offset."""
    if offset <= 0 or offset + 2 > len(tiff):
        return {}, 0
    n = int.from_bytes(tiff[offset : offset + 2], order)
    entries = {}
    for k in range(n):
        e = offset + 2 + 12 * k
        if e + 12 > len(tiff):
            break
        tag = int.from_bytes(tiff[e : e + 2], order)
        typ = int.from_bytes(tiff[e + 2 : e + 4], order)
        count = int.from_bytes(tiff[e + 4 : e + 8], order)
        if typ == 3 and count == 1:
            value = int.from_bytes(tiff[e + 8 : e + 10], order)
        else:
            value = int.from_bytes(tiff[e + 8 : e + 12], order)
        entries[tag] = (typ, count, value)
    nxt_pos = offset + 2 + 12 * n
    nxt = int.from_bytes(tiff[nxt_pos : nxt_pos + 4], order) if nxt_pos + 4 <= len(tiff) else 0
    return entries, nxt


def _jfxx_thumbnail(data: bytes) -> bytes | None:
    """JPEG preview stored in a JFIF extension segment (APP0 "JFXX", code 0x10)."""
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker in (0xDA, 0xD9):
            return None
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        payload = data[pos + 4 : pos + 2 + length]
        if marker == 0xE0 and payload.startswith(b"JFXX\x00") and len(payload) > 5 and payload[5] == 0x10:
            thumb = payload[6:]
            return thumb if thumb.startswith(b"\xff\xd8") else None
        pos += 2 + length
    return None


def exif_thumbnail(data: bytes) -> bytes | None:
    """The embedded JPEG preview (EXIF IFD1, else a JFIF extension), or None."""
    tiff = _app1_exif(data)
    if tiff is None or len(tiff) < 8:
        return _jfxx_thumbnail(data) if data.startswith(b"\xff\xd8") else None
    order = {b"II": "little", b"MM": "big"}.get(tiff[:2])
    if order is None:
        return None
    ifd0 = int.from_bytes(tiff[4:8], order)
    _, ifd1 = _ifd(tiff, ifd0, order)
    entries, _ = _ifd(tiff, ifd1, order)
    if 0x0201 in entries and 0x0202 in entries:
        start, length = entries[0x0201][2], entries[0x0202][2]
        thumb = tiff[start : start + length]
        if length and thumb.startswith(b"\xff\xd8"):
            return thumb
    return _jfxx_thumbnail(data)


def _trim_bars(thumb: np.ndarray, aspect: float, level: float = 24.0) -> np.ndarray:
    """Remove the black letterbox or pillarbox bars that some cameras add to keep
    a fixed preview size. The content size follows from the main image's aspect
    ratio ``aspect`` (width / height); the cut is made only if the bars are dark.
    """
    th, tw = thumb.shape[:2]
    gray = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY) if thumb.ndim == 3 else thumb
    if aspect > (tw / th) * 1.03:  # wider image: bars above and below
        ch = int(round(tw / aspect))
        top = (th - ch) // 2
        bars = np.concatenate([gray[:top].ravel(), gray[top + ch :].ravel()])
        if top > 0 and bars.size and bars.mean() < level:
            return thumb[top : top + ch]
    elif aspect < (tw / th) / 1.03:  # taller image: bars left and right
        cw = int(round(th * aspect))
        left = (tw - cw) // 2
        bars = np.concatenate([gray[:, :left].ravel(), gray[:, left + cw :].ravel()])
        if left > 0 and bars.size and bars.mean() < level:
            return thumb[:, left : left + cw]
    return thumb


@dataclass
class ThumbnailCheck:
    present: bool
    thumb_size: tuple[int, int] | None = None  # width, height after removing bars
    aspect_difference: float = 0.0  # relative
    correlation: float | None = None  # of the main image reduced to the preview size
    worst_block: tuple[int, int, float] | None = None  # x, y (main image pixels), mean abs difference
    median_block: float = 0.0

    @property
    def consistent(self) -> bool | None:
        if not self.present:
            return None
        if self.aspect_difference > 0.03:
            return False
        if self.correlation is None:
            return None
        local = self.worst_block is not None and self.worst_block[2] > max(4 * self.median_block, 12)
        return self.correlation >= 0.9 and not local


def compare_thumbnail(data: bytes, image: np.ndarray) -> ThumbnailCheck:
    raw = exif_thumbnail(data)
    if raw is None:
        return ThumbnailCheck(False)
    thumb = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    if thumb is None:
        return ThumbnailCheck(False)
    ih, iw = image.shape[:2]
    thumb = _trim_bars(thumb, iw / ih)
    th, tw = thumb.shape[:2]
    aspect_diff = abs((tw / th) - (iw / ih)) / (iw / ih)
    out = ThumbnailCheck(True, (tw, th), float(aspect_diff))
    if aspect_diff > 0.03:
        return out
    main = image if image.ndim == 3 else cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    small = cv.resize(main, (tw, th), interpolation=cv.INTER_AREA)
    a = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype(np.float64)
    b = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY).astype(np.float64)
    a0, b0 = a - a.mean(), b - b.mean()
    denom = np.sqrt((a0**2).sum() * (b0**2).sum())
    out.correlation = float((a0 * b0).sum() / denom) if denom > 0 else 0.0
    # blockwise differences after matching brightness and contrast
    b_fit = (b0 * (a0.std() / max(b0.std(), 1e-9))) + a.mean()
    diff = np.abs(a - b_fit)
    cell = max(4, min(th, tw) // 8)
    rows, cols = th // cell, tw // cell
    if rows and cols:
        blocks = diff[: rows * cell, : cols * cell].reshape(rows, cell, cols, cell).mean(axis=(1, 3))
        r, c = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
        sx, sy = iw / tw, ih / th
        out.worst_block = (int((c + 0.5) * cell * sx), int((r + 0.5) * cell * sy), float(blocks[r, c]))
        out.median_block = float(np.median(blocks))
    return out
