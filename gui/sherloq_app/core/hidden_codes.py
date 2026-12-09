"""Hidden codes: QR codes and barcodes stored where the eye cannot see them.

A QR code or barcode can be written into a low bit plane of one channel,
into the alpha channel, into the parity of palette indices, or added to the
picture at a contrast of a few levels. Each is invisible in the image and
plain in the right view. Every view below is searched with OpenCV's QR code
detector (finder patterns, with an ArUco based fallback) and its 1D barcode
detector (EAN, UPC, Code 128 and others, at full, half and quarter size since
it only reads bars of a certain width; only in the image and the exact bit
planes, since striped texture in other views can pass a barcode's mod 10
check digit); a code that decodes is reported
with the view and position.

Views: the image and each channel as they are; bit planes 0 to 3 of every
channel and all planes of a non constant alpha channel, also inverted
(a code stored with 1 for dark modules shows reversed); palette index
parity; and a contrast view (the residual against a wide blur, cut at zero)
that shows codes added at a few levels where the picture is flat.

QR codes with one pixel per module are too fine for the detector: bit
planes are also searched for the QR finder pattern itself (9 x 9 pixels with
its separator, matched exactly), and where three sit together that region
is enlarged four times and decoded.

QR codes and EAN or UPC barcodes carry error detection, so random texture
does not decode as a code by chance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

LOW_PLANES = 4  # bit planes 0..3 of every colour channel are searched
MAX_PIXELS = 24_000_000  # larger images are searched at half size (codes with modules of one pixel are lost)


@dataclass
class Code:
    view: str
    kind: str  # "QR" or the barcode type
    text: str
    points: np.ndarray  # 4 x 2 corner points in image coordinates
    hidden: bool  # found only outside the plain image views

    @property
    def box(self) -> tuple[int, int, int, int]:
        x0, y0 = self.points.min(0)
        x1, y1 = self.points.max(0)
        return int(x0), int(y0), int(x1), int(y1)


@dataclass
class CodeReport:
    codes: list[Code] = field(default_factory=list)
    views: list[str] = field(default_factory=list)
    scale: float = 1.0

    @property
    def hidden(self) -> list[Code]:
        return [c for c in self.codes if c.hidden]

    def summary_lines(self) -> list[str]:
        out = []
        if not self.codes:
            out.append(f"No QR code or barcode found in {len(self.views)} views.")
        for c in self.codes:
            where = "hidden in" if c.hidden else "visible in"
            x0, y0, x1, y1 = c.box
            out.append(f"{c.kind} {where} {c.view} at ({x0}, {y0}) to ({x1}, {y1}): “{c.text}”")
        if self.scale != 1:
            out.append(f"Searched at {self.scale:.2f} of full size: codes with one pixel modules may be missed.")
        return out


def _channels(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    img = np.asarray(image)
    if img.ndim == 2:
        return [("Gray", img)]
    names = ["Blue", "Green", "Red", "Alpha"][: img.shape[2]]
    return [(n, img[:, :, i]) for i, n in enumerate(names)]


def views(image: np.ndarray, palette_index: np.ndarray | None = None):
    """(name, uint8 image, plain) for every view searched; plain views show
    what anyone sees, a code found only elsewhere is hidden."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = (img >> 8).astype(np.uint8) if img.dtype == np.uint16 else np.clip(img, 0, 255).astype(np.uint8)
    chans = _channels(img)
    color = [c for n, c in chans if n != "Alpha"]
    gray = cv.cvtColor(np.dstack(color[:3]), cv.COLOR_BGR2GRAY) if len(color) >= 3 else color[0]
    yield "Image", gray, True
    for name, c in chans:
        if name in ("Gray", "Alpha"):
            continue
        yield f"{name} channel", c, False
    for name, c in chans:
        if c.min() == c.max():
            continue
        planes = range(8) if name == "Alpha" else range(LOW_PLANES)
        for b in planes:
            p = ((c >> b) & 1).astype(np.uint8)
            if p.min() == p.max():
                continue
            yield f"{name} bit plane {b}", p * 255, False
            yield f"{name} bit plane {b} inverted", (1 - p) * 255, False
    if palette_index is not None:
        p = (palette_index & 1).astype(np.uint8)
        if p.min() != p.max():
            yield "Palette index parity", p * 255, False
            yield "Palette index parity inverted", (1 - p) * 255, False
    yield from contrast_views(gray)


def contrast_views(image: np.ndarray):
    """The residual against a wide blur, cut at zero, and its inverse."""
    g = image if image.ndim == 2 else cv.cvtColor(np.ascontiguousarray(image[:, :, :3]), cv.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    r = cv.GaussianBlur(g, (0, 0), 0.7) - cv.GaussianBlur(g, (0, 0), 6)
    yield "Contrast residual", ((r > 0) * 255).astype(np.uint8), False
    yield "Contrast residual inverted", ((r <= 0) * 255).astype(np.uint8), False


BAR_MIN_CONSISTENCY = 0.8  # genuine barcodes score 0.99 or more, texture misreads 0.7 or less


def bar_consistency(img: np.ndarray, pts: np.ndarray) -> float:
    """How alike the scan lines across a decoded 1D barcode are at different
    heights of its bars (mean correlation of six lines, the better of the two
    axes of the quad). Real bars are straight extrusions and score near 1;
    striped texture that happens to pass the check digit does not."""
    g = img if img.ndim == 2 else cv.cvtColor(img[:, :, :3], cv.COLOR_BGR2GRAY)
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    if len(p) != 4:
        return 0.0
    best = 0.0
    for k in range(2):
        q = np.roll(p, k, 0)
        w = int(max(np.linalg.norm(q[1] - q[0]), 8))
        h = int(max(np.linalg.norm(q[2] - q[1]), 8))
        m = cv.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        r = cv.warpPerspective(g, m, (w, h), flags=cv.INTER_LINEAR).astype(np.float32)
        rows = r[int(h * 0.15) : int(h * 0.85)]
        if len(rows) < 3 or rows.std() < 1:
            continue
        rows = rows[np.linspace(0, len(rows) - 1, 6).astype(int)]
        rows = rows - rows.mean(1, keepdims=True)
        n = np.linalg.norm(rows, axis=1) + 1e-6
        c = (rows @ rows.T) / np.outer(n, n)
        best = max(best, float(c[np.triu_indices(len(rows), 1)].mean()))
    return best


class _Detectors:
    def __init__(self):
        self.qr = cv.QRCodeDetectorAruco()
        self.qr_plain = cv.QRCodeDetector()
        self.bar = cv.barcode.BarcodeDetector()

    def run(self, img: np.ndarray, barcodes: bool = True) -> list[tuple[str, str, np.ndarray]]:
        out = []
        for det in (self.qr, self.qr_plain):
            try:
                ok, texts, pts, _ = det.detectAndDecodeMulti(img)
            except cv.error:
                ok = False
            if ok and pts is not None:
                for t, p in zip(texts, pts):
                    if t:
                        out.append(("QR", t, np.asarray(p, np.float32).reshape(-1, 2)))
            if out:
                break
        # the 1D detector only decodes bars of a certain width: try three scales
        for scale in (1.0, 0.5, 0.25) if barcodes else ():
            if min(img.shape[:2]) * scale < 48:
                break
            small = img if scale == 1 else cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            try:
                ok, texts, types, pts = self.bar.detectAndDecodeWithType(small)
            except cv.error:
                ok = False
            found = False
            if ok and pts is not None:
                for t, k, p in zip(texts, types, pts):
                    q = np.asarray(p, np.float32).reshape(-1, 2) / scale
                    if t and bar_consistency(img, q) >= BAR_MIN_CONSISTENCY:
                        out.append((str(k), t, q))
                        found = True
            if found:
                break
        return out


def _finder_template() -> np.ndarray:
    """A QR finder pattern at one pixel per module with its light separator,
    as image values (dark 0, light 255)."""
    t = np.full((9, 9), 255, np.float32)
    t[1:8, 1:8] = 0
    t[2:7, 2:7] = 255
    t[3:6, 3:6] = 0
    return t


FINDER = _finder_template()
FINDER_MISMATCH = 2  # pixels of the 81 that may differ


def small_module_regions(plane: np.ndarray, pad: int = 12) -> list[tuple[int, int, int, int]]:
    """Regions holding three or more exact QR finder patterns at one pixel
    per module (random bits match all 81 pixels with probability 2^-81)."""
    if min(plane.shape) < 21:
        return []
    d = cv.matchTemplate(plane.astype(np.float32), FINDER, cv.TM_SQDIFF) / (255.0**2)
    ys, xs = np.nonzero(d <= FINDER_MISMATCH + 0.5)
    if len(ys) < 3:
        return []
    pts = np.stack([xs + 4, ys + 4], 1)
    regions = []
    used = np.zeros(len(pts), bool)
    for i in range(len(pts)):  # group finder centres lying within a code's span
        if used[i]:
            continue
        near = np.flatnonzero(np.abs(pts - pts[i]).max(1) <= 180)
        used[near] = True
        if len(near) >= 3:
            x0, y0 = pts[near].min(0) - 4 - pad
            x1, y1 = pts[near].max(0) + 5 + pad
            regions.append((max(0, x0), max(0, y0), min(plane.shape[1], x1), min(plane.shape[0], y1)))
    return regions[:8]


def _small_codes(det: "_Detectors", plane: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    out = []
    for x0, y0, x1, y1 in small_module_regions(plane):
        crop = cv.copyMakeBorder(plane[y0:y1, x0:x1], 8, 8, 8, 8, cv.BORDER_CONSTANT, value=255)
        big = cv.resize(crop, None, fx=4, fy=4, interpolation=cv.INTER_NEAREST)
        for kind, text, pts in det.run(big):
            if kind == "QR":
                out.append((kind, text, pts / 4 - 8 + np.array([x0, y0], np.float32)))
    return out


def _inside(pts: np.ndarray, shape, margin: float = 0.02) -> bool:
    h, w = shape[:2]
    m = margin * max(h, w)
    return bool((pts[:, 0] >= -m).all() and (pts[:, 0] <= w + m).all() and (pts[:, 1] >= -m).all() and (pts[:, 1] <= h + m).all())


def search(image: np.ndarray, palette_index: np.ndarray | None = None, progress=None) -> CodeReport:
    img = np.asarray(image)
    scale = 1.0
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        scale = 0.5
        img = img[::2, ::2]
        palette_index = palette_index[::2, ::2] if palette_index is not None else None
    report = CodeReport(scale=scale)
    det = _Detectors()
    seen: dict[tuple[str, str], Code] = {}
    all_views = list(views(img, palette_index))
    for i, (name, v, plain) in enumerate(all_views):
        report.views.append(name)
        # barcodes have only a mod 10 check digit, and striped texture in the
        # channel and contrast views can read as one: they are searched in the
        # image itself and in the exact bit planes only
        exact = "bit plane" in name or "parity" in name
        found = [f for f in det.run(v, barcodes=plain or exact) if _inside(f[2], v.shape)]
        if not found and not plain and ("bit plane" in name or "parity" in name):
            found = _small_codes(det, v)
        for kind, text, pts in found:
            key = (kind, text)
            code = Code(name, kind, text, pts / scale, not plain)
            if key not in seen:
                seen[key] = code
                report.codes.append(code)
            elif plain and seen[key].hidden:  # visible after all
                seen[key].hidden = False
                seen[key].view = name
        if progress:
            progress(i + 1, len(all_views))
    return report


def palette_indices(filename: str) -> np.ndarray | None:
    try:
        from PIL import Image

        with Image.open(filename) as im:
            if im.mode != "P":
                return None
            return np.asarray(im)
    except Exception:  # noqa: BLE001
        return None


def view_image(image: np.ndarray, name: str, palette_index: np.ndarray | None = None) -> np.ndarray | None:
    """The named view at full size, for display."""
    for n, v, _ in views(image, palette_index):
        if n == name:
            return v
    return None
