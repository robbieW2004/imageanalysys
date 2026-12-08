"""Lateral chromatic aberration consistency.

A lens bends red, green and blue light slightly differently, so the red and
blue images are the green image scaled about the optical centre: the shift
of a colour channel against green grows linearly with the distance from that
centre and points along the radius. A region pasted from elsewhere in the
frame, or from another photo, carries the shifts of the place it came from.

After M. K. Johnson and H. Farid, "Exposing digital forgeries through
chromatic aberration", ACM Multimedia and Security Workshop 2006: the shift
of red and blue against green is measured block by block (here by an
iterative Lucas Kanade fit on contrast normalized channels, to a hundredth of
a pixel on good edges), one radial model ``shift = k * (position - centre)``
is fitted to all blocks with robust weights, and every block's departure from
the model is reported in pixels and as a robust z score.

Many cameras and raw converters correct lateral aberration before saving, and
long lenses have little of it: :attr:`CaMap.measurable` says whether the image
has enough aberration for the map to mean anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

MIN_CORRELATION = 0.8  # aligned channels must agree this well (rejects colour edges)
MIN_TEXTURE = 0.003  # smallest gradient eigenvalue per pixel of the normalized block
MARGIN = 4  # pixels around a block for the warp


@dataclass
class RadialModel:
    k: float  # shift per pixel of distance from the centre (negative: channel magnified)
    cx: float
    cy: float
    rms: float  # robust spread of the block residuals (pixels)
    used: int  # blocks in the fit

    def predict(self, xy: np.ndarray) -> np.ndarray:
        return self.k * (xy - np.array([self.cx, self.cy]))

    def edge_shift(self, shape: tuple[int, int]) -> float:
        """Model shift at the image corner farthest from the centre (pixels)."""
        h, w = shape
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
        return float(np.abs(self.k) * np.max(np.hypot(*(corners - [self.cx, self.cy]).T)))


@dataclass
class CaMap:
    block: int
    shape: tuple[int, int]
    centres: np.ndarray  # (rows, cols, 2) block centres (x, y)
    shifts: dict = field(default_factory=dict)  # channel -> (rows, cols, 2) measured shift, NaN if unusable
    models: dict = field(default_factory=dict)  # channel -> RadialModel or None
    deviation: np.ndarray | None = None  # (rows, cols) pixels, worst channel; NaN if unusable
    z: np.ndarray | None = None  # (rows, cols) robust z score of the deviation

    @property
    def measurable(self) -> bool:
        """At least one channel has an aberration well above its measurement noise."""
        return any(
            m is not None and m.edge_shift(self.shape) >= max(0.3, 4 * m.rms) for m in self.models.values()
        )

    def summary(self) -> str:
        parts = []
        for name, m in self.models.items():
            if m is None:
                parts.append(f"{name}: too few usable blocks")
                continue
            parts.append(
                f"{name}: {m.edge_shift(self.shape):.2f} px at the far corner, centre ({m.cx:.0f}, {m.cy:.0f}), "
                f"block scatter {m.rms:.3f} px over {m.used} blocks"
            )
        head = (
            "<b>Lateral chromatic aberration measurable.</b> "
            if self.measurable
            else "<b>Too little chromatic aberration to test</b> (corrected in camera or by the raw converter, a "
            "long lens, or a small or resized image); the map is not meaningful. "
        )
        flagged = ""
        if self.measurable and self.z is not None and np.isfinite(self.z).any():
            flagged = f" {int(np.nansum(self.z > 4))} block(s) depart from the model by more than 4 robust sigma."
        return head + "; ".join(parts) + "." + flagged


def _normalize(a: np.ndarray) -> tuple[np.ndarray, float]:
    sd = float(a.std())
    return (a - a.mean()) / max(sd, 1e-6), sd


def block_shift(ref: np.ndarray, other: np.ndarray, iterations: int = 6) -> tuple[np.ndarray, float, float]:
    """Shift ``s`` with other(x) ~ ref(x + s) on the inner block (MARGIN cut).

    ``ref`` and ``other`` are float32 windows of the same size. Returns the
    shift (x, y), the final normalized correlation and the texture (smallest
    eigenvalue of the normalized gradient matrix per pixel)."""
    h, w = ref.shape
    m = MARGIN
    inner = (slice(m, h - m), slice(m, w - m))
    target, _ = _normalize(other[inner])
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    s = np.zeros(2)
    corr, texture = 0.0, 0.0
    for _ in range(iterations):
        if np.any(np.abs(s) > m - 1):
            return np.array([np.nan, np.nan]), 0.0, 0.0
        warped = cv.remap(ref, xs + np.float32(s[0]), ys + np.float32(s[1]), cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT)
        gy, gx = np.gradient(warped)
        g, sd = _normalize(warped[inner])
        gx, gy = gx[inner] / max(sd, 1e-6), gy[inner] / max(sd, 1e-6)
        e = target - g
        a = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]])
        texture = float(np.linalg.eigvalsh(a)[0]) / e.size
        corr = float(np.mean(target * g))
        if texture <= 1e-9:
            break
        ds = np.linalg.solve(a, [np.sum(gx * e), np.sum(gy * e)])
        s = s + ds
        if np.hypot(*ds) < 1e-3:
            break
    return s, corr, texture


def _fit(xy: np.ndarray, s: np.ndarray, weight: np.ndarray, iterations: int = 10) -> RadialModel | None:
    """Robust (Huber reweighted) least squares for s = k * xy + (a, b)."""
    if len(xy) < 6:
        return None
    w = weight.copy()
    k = a = b = 0.0
    scale = 1.0
    for _ in range(iterations):
        # rows: x equations then y equations
        A = np.zeros((2 * len(xy), 3))
        A[: len(xy), 0], A[: len(xy), 1] = xy[:, 0], 1
        A[len(xy) :, 0], A[len(xy) :, 2] = xy[:, 1], 1
        y = np.concatenate([s[:, 0], s[:, 1]])
        ww = np.sqrt(np.concatenate([w, w]))
        k, a, b = np.linalg.lstsq(A * ww[:, None], y * ww, rcond=None)[0]
        res = np.hypot(s[:, 0] - (k * xy[:, 0] + a), s[:, 1] - (k * xy[:, 1] + b))
        scale = 1.4826 * float(np.median(res)) + 1e-4
        w = weight * np.minimum(1.0, 1.5 * scale / np.maximum(res, 1e-12))
    if abs(k) < 1e-12:
        cx, cy = float(xy[:, 0].mean()), float(xy[:, 1].mean())
    else:
        cx, cy = -a / k, -b / k
    return RadialModel(float(k), float(cx), float(cy), float(scale), len(xy))


def analyse(image: np.ndarray, block: int = 96) -> CaMap:
    """Red and blue shift against green per block, the radial model of each,
    and each block's departure from it."""
    if image.ndim != 3:
        raise ValueError("chromatic aberration needs a colour image")
    h, w = image.shape[:2]
    rows, cols = h // block, w // block
    planes = [np.ascontiguousarray(image[:, :, c], dtype=np.float32) for c in range(3)]
    b_ch, g_ch, r_ch = planes
    centres = np.zeros((rows, cols, 2))
    out = CaMap(block, (h, w), centres)
    m = MARGIN
    for name, ch in (("red", r_ch), ("blue", b_ch)):
        shift = np.full((rows, cols, 2), np.nan)
        weight = np.zeros((rows, cols))
        for i in range(rows):
            for j in range(cols):
                y0, x0 = i * block, j * block
                centres[i, j] = (x0 + block / 2, y0 + block / 2)
                ya, yb = max(y0 - m, 0), min(y0 + block + m, h)
                xa, xb = max(x0 - m, 0), min(x0 + block + m, w)
                ref, other = g_ch[ya:yb, xa:xb], ch[ya:yb, xa:xb]
                if ref.std() < 2 or other.std() < 2:
                    continue
                s, corr, texture = block_shift(ref, other)
                if not np.all(np.isfinite(s)) or corr < MIN_CORRELATION or texture < MIN_TEXTURE:
                    continue
                shift[i, j] = s
                weight[i, j] = texture * corr
        good = np.isfinite(shift[..., 0])
        out.shifts[name] = shift
        out.models[name] = _fit(centres[good], shift[good], weight[good])
    deviation = np.full((rows, cols), np.nan)
    z = np.full((rows, cols), np.nan)
    for name, model in out.models.items():
        if model is None:
            continue
        s = out.shifts[name]
        d = np.hypot(*(s - model.predict(centres)).transpose(2, 0, 1))
        zz = d / max(model.rms, 0.02)  # measurement noise floor: hundredths of a pixel
        deviation = np.fmax(deviation, d)
        z = np.fmax(z, zz)
    out.deviation, out.z = deviation, z
    return out


def score_map(image: np.ndarray, block: int = 96) -> np.ndarray:
    """Per pixel z score of the block departures (0 where unmeasurable)."""
    out = np.zeros(image.shape[:2], np.float32)
    if image.ndim != 3:
        return out
    m = analyse(image, block)
    if not m.measurable:
        return out
    z = np.where(np.isfinite(m.z), m.z, 0).astype(np.float32)
    big = np.kron(z, np.ones((block, block), np.float32))
    out[: big.shape[0], : big.shape[1]] = big
    return out


def render_vectors(image: np.ndarray, m: CaMap, channel: str = "red", gain: float | None = None) -> np.ndarray:
    """The image, darkened, with each block's measured shift (white) and the
    model's (cyan) drawn as arrows magnified ``gain`` times (default: the
    largest model shift spans 40% of a block)."""
    out = (image.astype(np.float32) * 0.45).astype(np.uint8)
    model = m.models.get(channel)
    shift = m.shifts.get(channel)
    if shift is None:
        return out
    if gain is None:
        top = model.edge_shift(m.shape) if model is not None else np.nanmax(np.abs(shift), initial=0)
        gain = 0.4 * m.block / max(top, 0.05)
    thick = max(1, m.block // 48)
    rows, cols = shift.shape[:2]
    for i in range(rows):
        for j in range(cols):
            c = m.centres[i, j]
            p0 = (int(c[0]), int(c[1]))
            if model is not None:
                d = model.predict(c[None])[0] * gain
                cv.arrowedLine(out, p0, (int(c[0] + d[0]), int(c[1] + d[1])), (255, 255, 0), thick, cv.LINE_AA, tipLength=0.25)
            if np.all(np.isfinite(shift[i, j])):
                d = shift[i, j] * gain
                hot = m.z is not None and np.isfinite(m.z[i, j]) and m.z[i, j] > 4
                colour = (0, 0, 255) if hot else (255, 255, 255)
                cv.arrowedLine(out, p0, (int(c[0] + d[0]), int(c[1] + d[1])), colour, thick, cv.LINE_AA, tipLength=0.25)
    return out
