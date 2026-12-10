"""Embedded Media: every picture, depth map and clip a file carries besides
its main image, and how each differs from the main picture.

Cameras and phones store far more than one picture per file: the Exif
thumbnail, a larger preview in the maker notes or the MPF index (Multi
Picture Format, CIPA DC-007), HDR gain maps, depth maps and the unblurred
original of a portrait shot (Google Camera's GImage and GDepth XMP), the
video clip of a motion photo appended after the image, Samsung's trailer
blocks, Photoshop's and FlashPix previews, the thermal image of a FLIR
camera. Editors often rewrite the main image and leave these untouched, so
an embedded preview can still show the picture before a crop or a retouch.

ExifTool finds the payloads it knows (all binary tags); a walk of the
bytes after the main image adds the JPEG, PNG and MP4 files appended
there. Each payload is recognised by its signature, decoded when it is an
image or a video, and compared with the main picture: same picture, a crop
of it, the same picture with regions that differ, or another picture.

No Qt dependency.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

MIN_BYTES = 64
SAME_MATCH = 0.6  # correlation to accept the same framing
CROP_MATCH = 0.85  # and a crop, which has more freedom to fit by chance
CROP_AREA = 0.85  # a match covering more of the embedded picture is the same framing
KINDS = {"jpeg": "JPEG image", "png": "PNG image", "tiff": "TIFF image", "webp": "WebP image", "heic": "HEIF image",
         "mp4": "MP4 / QuickTime video", "data": "binary data"}


@dataclass
class Item:
    source: str  # where it was found
    data: bytes
    kind: str = "data"
    offset: int | None = None  # byte offset in the file, when known
    note: str = ""
    image: np.ndarray | None = field(default=None, repr=False)  # decoded picture (BGR or gray)
    frames: list = field(default_factory=list, repr=False)  # video frames (first, middle, last)
    comparison: Comparison | None = None

    @property
    def label(self) -> str:
        size = f"{self.image.shape[1]} x {self.image.shape[0]}" if self.image is not None else ""
        return ", ".join(x for x in (KINDS.get(self.kind, self.kind), size, f"{len(self.data):,} bytes") if x)

    @property
    def extension(self) -> str:
        return {"jpeg": "jpg", "data": "bin"}.get(self.kind, self.kind)


@dataclass
class Comparison:
    verdict: str  # "same", "same, regions differ", "crop", "different", "not comparable"
    similarity: float  # normalized correlation after alignment, -1 to 1
    detail: str
    box: tuple[int, int, int, int] | None = None  # where the main picture lies in the embedded one (x, y, w, h)
    diff: np.ndarray | None = field(default=None, repr=False)  # change map in the main picture's geometry, 0..1
    changed: float = 0.0  # share of the area that differs
    rotation: int = 0  # quarter turns of the embedded picture (np.rot90) to match the main one


def kind_of(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if b[:4] in (b"II*\0", b"MM\0*"):
        return "tiff"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "webp"
    if b[4:8] == b"ftyp":
        brand = b[8:12]
        return "heic" if brand in (b"heic", b"heix", b"mif1", b"msf1", b"avif") else "mp4"
    return "data"


# ------------------------------------------------------------------ finding
def exiftool_payloads(path: str, exe: str | None) -> list[Item]:
    """Every binary tag ExifTool extracts (base64 in its JSON output)."""
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "-j", "-b", "-a", "-G1", "-ee", path], capture_output=True, timeout=120, check=False
        ).stdout
        tags = json.loads(out.decode("utf-8", "replace"))[0]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return []
    items = []
    for key, value in tags.items():
        if not (isinstance(value, str) and value.startswith("base64:")):
            continue
        try:
            b = base64.b64decode(value[7:])
        except ValueError:
            continue
        if len(b) < MIN_BYTES or "ICC_Profile" in key:
            continue
        items.append(Item(key.replace(":", " "), b, kind_of(b)))
    return items


def _mp4_end(data: bytes, pos: int) -> int:
    """End of the ISO media file starting at ``pos`` (walking its top level boxes)."""
    n, p = len(data), pos
    while p + 8 <= n:
        size = int.from_bytes(data[p : p + 4], "big")
        box = data[p + 4 : p + 8]
        if size == 1 and p + 16 <= n:
            size = int.from_bytes(data[p + 8 : p + 16], "big")
        elif size == 0:
            return n
        if size < 8 or not all(32 <= c < 127 for c in box):
            break
        p += size
    return min(p, n)


def _png_end(data: bytes, pos: int) -> int | None:
    p, n = pos + 8, len(data)
    while p + 12 <= n:
        length = int.from_bytes(data[p : p + 4], "big")
        kind = data[p + 4 : p + 8]
        p += 12 + length
        if kind == b"IEND":
            return min(p, n)
    return None


def appended_payloads(data: bytes) -> list[Item]:
    """JPEG, PNG and MP4 files stored after the main image."""
    from gui.sherloq_app.core.stego_file import jpeg_end

    if data[:3] == b"\xff\xd8\xff":
        start = jpeg_end(data, 0)
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        start = _png_end(data, 0)
    else:
        return []
    items: list[Item] = []
    p = start or len(data)
    n = len(data)
    while p < n:
        nxt = []
        for sig in (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"ftyp"):
            i = data.find(sig, p)
            if i >= 0:
                nxt.append(i - 4 if sig == b"ftyp" else i)
        nxt = [i for i in nxt if i >= p]
        if not nxt:
            break
        i = min(nxt)
        k = kind_of(data[i : i + 16])
        end = None
        if k == "jpeg":
            end = jpeg_end(data, i)
        elif k == "png":
            end = _png_end(data, i)
        elif k in ("mp4", "heic"):
            end = _mp4_end(data, i)
        if end is None or end - i < MIN_BYTES:
            p = i + 4
            continue
        items.append(Item(f"after the image at byte {i:,}", data[i:end], k, i))
        p = end
    return items


def find(path: str, exe: str | None = None) -> list[Item]:
    """All embedded payloads of the file, without duplicates, decoded."""
    with open(path, "rb") as f:
        data = f.read()
    items = exiftool_payloads(path, exe) + appended_payloads(data)
    seen: dict[str, Item] = {}
    out = []
    for it in items:
        h = hashlib.sha1(it.data).hexdigest()
        if h in seen:
            seen[h].note = (seen[h].note + "; " if seen[h].note else "") + f"also listed as {it.source}"
            continue
        seen[h] = it
        if it.offset is None:
            i = data.find(it.data[:64]) if len(it.data) >= 64 else -1
            it.offset = i if i >= 0 else None
        decode(it)
        out.append(it)
    return out


# ---------------------------------------------------------------- decoding
def decode(item: Item) -> None:
    if item.kind in ("jpeg", "png", "tiff", "webp"):
        img = cv.imdecode(np.frombuffer(item.data, np.uint8), cv.IMREAD_UNCHANGED)
        if img is not None and img.dtype != np.uint8:
            img = cv.normalize(img.astype(np.float64), None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        item.image = img
    elif item.kind == "mp4":
        item.frames = video_frames(item.data)
        if item.frames:
            item.image = item.frames[0]


def video_frames(data: bytes, count: int = 3) -> list[np.ndarray]:
    """First, middle and last frame of a video payload (OpenCV's own decoder)."""
    fd, path = tempfile.mkstemp(suffix=".mp4")
    frames = []
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv.VideoCapture(path)
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        wanted = sorted({0, max(total // 2, 0), max(total - 1, 0)})[:count] if total > 0 else [0]
        for k in wanted:
            cap.set(cv.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
        cap.release()
    except cv.error:
        pass
    finally:
        os.remove(path)
    return frames


# --------------------------------------------------------------- comparing
def _gray(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv.cvtColor(img[:, :, :3], cv.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _locate(G: np.ndarray, E: np.ndarray, work: int = 320) -> tuple[float, tuple | None, int]:
    """Best match of the main picture G in the embedded picture E: (score,
    box in E's rotated coordinates, quarter turns of E)."""
    best = (-2.0, None, 0)
    # the main picture may be rotated against a preview the editor did not update
    for rot in range(4):
        e = np.rot90(E, rot)
        eh, ew = e.shape
        s = work / max(eh, ew)
        es = cv.resize(e, (max(8, round(ew * s)), max(8, round(eh * s))), interpolation=cv.INTER_AREA)
        # fine texture does not survive a thumbnail's resampling: match the coarse picture
        sigma = max(1.0, 0.6 * es.shape[1] / min(ew, work))
        es = cv.GaussianBlur(es, (0, 0), sigma)
        # same framing: scale the main picture to the embedded one
        gm = cv.GaussianBlur(cv.resize(G, es.shape[::-1], interpolation=cv.INTER_AREA), (0, 0), sigma)
        aspect = abs(np.log((G.shape[1] / G.shape[0]) / (ew / eh)))
        if aspect < 0.08:  # thumbnails round their size: a slight stretch is still the same framing
            c = _robust_ncc(gm, es)
            if c > best[0]:
                best = (c, (0, 0, ew, eh), rot)
        # the main picture as a crop of the embedded one
        for f in np.linspace(0.3, 0.99, 24):
            tw = es.shape[1] * f
            th = tw * G.shape[0] / G.shape[1]
            if th > es.shape[0]:
                th = es.shape[0] * f
                tw = th * G.shape[1] / G.shape[0]
            tw, th = round(tw), round(th)
            if tw < 12 or th < 12 or tw > es.shape[1] or th > es.shape[0]:
                continue
            tpl = cv.GaussianBlur(cv.resize(G, (tw, th), interpolation=cv.INTER_AREA), (0, 0), sigma)
            if tpl.std() < 1:
                continue
            r = cv.matchTemplate(es, tpl, cv.TM_CCOEFF_NORMED)
            _, c, _, loc = cv.minMaxLoc(r)
            if c > 0.3:  # placed by the global match, judged by the local ones (robust to an edit)
                c = _robust_ncc(tpl, es[loc[1] : loc[1] + th, loc[0] : loc[0] + tw])
            if c > max(best[0] + 0.01, CROP_MATCH):
                best = (float(c), (round(loc[0] / s), round(loc[1] / s), round(tw / s), round(th / s)), rot)
    return best


def _robust_ncc(a: np.ndarray, b: np.ndarray, cells: int = 6) -> float:
    """Median correlation over a grid of cells: an edited region spoils a
    few cells, not the verdict."""
    h, w = a.shape
    vals = []
    for i in range(cells):
        for j in range(cells):
            ys, xs = slice(i * h // cells, (i + 1) * h // cells), slice(j * w // cells, (j + 1) * w // cells)
            ca, cb = a[ys, xs], b[ys, xs]
            if ca.size < 16 or ca.std() < 2 or cb.std() < 2:
                continue
            vals.append(_ncc(ca, cb))
    if len(vals) < cells * cells // 4:
        return _ncc(a, b)
    return float(np.median(vals))


def compare(main: np.ndarray, emb: np.ndarray) -> Comparison:
    """Where the main picture lies in the embedded one and what differs."""
    if emb is None or min(emb.shape[:2]) < 64:
        return Comparison("not comparable", 0.0, "too small to compare")
    if _gray(emb).std() < 2:
        return Comparison("blank", 0.0, "a uniform picture (some cameras write an empty thumbnail)")
    G0 = _gray(main)
    k = 1024 / max(G0.shape)
    G = cv.resize(G0, (round(G0.shape[1] * k), round(G0.shape[0] * k)), interpolation=cv.INTER_AREA) if k < 1 else G0
    trimmed, trim = trim_bars(emb)
    # dark picture content can look like bars: keep the version that matches better
    first = _locate(G, _gray(emb))
    if trim:
        second = _locate(G, _gray(trimmed))
        if second[0] > first[0]:
            first, emb = second, trimmed
        else:
            trim = False
    c, box, rot = first
    if box is None or c < SAME_MATCH:
        return Comparison("different", max(c, -1.0), "does not match the main picture: another picture, a depth or gain map, or a heavy edit")
    e = np.rot90(emb, rot)
    x, y, w, h = box
    region = e[y : y + h, x : x + w]
    diff, changed = change_map(main, region)
    cover = w * h / (e.shape[0] * e.shape[1])
    full = cover > CROP_AREA or _bars_only(e, box)
    turn = f" (stored turned by {90 * rot} degrees)" if rot else ""
    if not full:
        verdict = "crop"
        detail = (f"the main picture is a crop of this one{turn} covering {100 * w * h / (e.shape[0] * e.shape[1]):.0f}% "
                  f"of it: the rest was cut away after it was stored")
    else:
        verdict = "same"
        detail = f"the same framing as the main picture{turn}"
        if cover < 0.97:
            detail = f"nearly the same framing as the main picture{turn}, a little wider at the edges (cameras frame previews loosely)"
    if trim:
        detail += "; black bars around it were left out"
    if changed > 0.002:
        verdict = "same, regions differ" if verdict == "same" else "crop, regions differ"
        detail += f"; {100 * changed:.1f}% of the area differs beyond the compression noise (marked in the change map)"
    return Comparison(verdict, c, detail, box if not full else None, diff, changed, rot)


def change_map(main: np.ndarray, region: np.ndarray, block: int = 8) -> tuple[np.ndarray, float]:
    """Blocks where the embedded picture differs from the main one beyond the
    noise of their different sizes and compressions, in the main picture's
    geometry (0..1 strength) and the share of blocks marked."""
    eh, ew = region.shape[:2]
    a = _gray(cv.resize(main, (ew, eh), interpolation=cv.INTER_AREA))
    b = _gray(region)
    # a preview may have its own tone curve: match the histograms
    b = _match_histogram(b, a)
    a = cv.GaussianBlur(a, (3, 3), 0.8)
    b = cv.GaussianBlur(b, (3, 3), 0.8)
    # and a slightly different framing: align it with a small affine warp
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 60, 1e-5)
        _, warp = cv.findTransformECC(a, b, warp, cv.MOTION_AFFINE, crit, None, 5)
        if np.abs(warp[:, :2] - np.eye(2)).max() < 0.05 and np.abs(warp[:, 2]).max() < 0.05 * max(eh, ew):
            b = cv.warpAffine(b, warp, (ew, eh), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)
    except cv.error:
        pass
    d = np.abs(a - b)
    blk = max(3, round(block * max(eh, ew) / 640))
    m = cv.resize(cv.blur(d, (blk, blk)), (max(1, ew // blk), max(1, eh // blk)), interpolation=cv.INTER_AREA)
    med = float(np.median(m))
    mad = float(np.median(np.abs(m - med))) + 1e-3
    level = max(med + 8 * 1.4826 * mad, med + 10.0)
    mask = m > level
    mask[[0, -1], :] = False  # the outermost blocks carry resampling and bar edges
    mask[:, [0, -1]] = False
    # isolated blocks are edges the resampling moved: keep groups
    mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # and regions smaller than 6 blocks and 0.2% of the picture are noise
    count, lab, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    small = max(6, round(0.004 * mask.size))
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv.CC_STAT_AREA] >= small
    mask = keep[lab]
    strength = np.clip((m - level) / max(level, 1.0), 0, 1) * mask
    out = cv.resize(strength.astype(np.float32), (main.shape[1], main.shape[0]), interpolation=cv.INTER_NEAREST)
    return out, float(mask.mean())


def _bars_only(img: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """The match spans one full axis and only flat bands lie outside it: a
    letterboxed thumbnail, not a crop."""
    g = _gray(img)
    h, w = g.shape
    x, y, bw, bh = box
    tol = 0.04
    if x <= tol * w and x + bw >= (1 - tol) * w:
        bands = [g[: max(y - 1, 0)], g[min(y + bh + 1, h) :]]
    elif y <= tol * h and y + bh >= (1 - tol) * h:
        bands = [g[:, : max(x - 1, 0)], g[:, min(x + bw + 1, w) :]]
    else:
        return False
    bands = [b for b in bands if b.size]
    return bool(bands) and all(b.std() < 12 for b in bands)


def _match_histogram(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    _, s_idx, s_counts = np.unique(np.round(src).ravel(), return_inverse=True, return_counts=True)
    r_vals, r_counts = np.unique(np.round(ref).ravel(), return_counts=True)
    s_q = np.cumsum(s_counts) / src.size
    r_q = np.cumsum(r_counts) / ref.size
    return np.interp(s_q, r_q, r_vals)[s_idx].reshape(src.shape).astype(np.float32)


def trim_bars(img: np.ndarray, level: float = 16.0) -> tuple[np.ndarray, bool]:
    """Remove uniform dark bars a camera adds to fit a thumbnail's aspect
    (the row of blending next to them is left to the change map's border)."""
    g = _gray(img)
    rows = (g.mean(1) < level) & (g.std(1) < 8)
    cols = (g.mean(0) < level) & (g.std(0) < 8)
    top = int(np.argmin(rows)) if rows.any() else 0
    bottom = int(np.argmin(rows[::-1])) if rows.any() else 0
    left = int(np.argmin(cols)) if cols.any() else 0
    right = int(np.argmin(cols[::-1])) if cols.any() else 0
    if rows.all() or cols.all() or top + bottom + left + right == 0:
        return img, False
    h, w = g.shape
    if h - top - bottom < h * 0.5 or w - left - right < w * 0.5:
        return img, False
    return img[top : h - bottom, left : w - right], True


def analyse(path: str, main: np.ndarray, exe: str | None = None) -> list[Item]:
    items = find(path, exe)
    for it in items:
        if it.image is not None and not it.frames:
            it.comparison = compare(main, it.image)
    return items
