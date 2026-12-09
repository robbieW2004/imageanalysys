"""Processing history: what happened to this file, step by step.

Analysts reason in histories ("taken on a phone, cropped, resized, sent through
a messenger"), yet each clue lives in a different tool. This module gathers
the clues that can be measured automatically and orders them into a timeline,
each step with its evidence and a strength:

* JPEG block grid: every JPEG compression leaves an 8x8 grid of block
  boundaries anchored at the top left corner. A grid that does not start at
  (0, 0) means the image was cropped after that compression. Measured from
  second order differences across each boundary (linear gradients cancel),
  voted over 16 independent strips of the image.
* Last JPEG quality: from the file's quantization tables (exact for libjpeg
  based encoders) or from the recompression curve's dip.
* Earlier JPEG compression: a second dip in the recompression curve at a
  different quality (Farid, "Exposing digital forgeries from JPEG ghosts",
  IEEE TIFS 4(1), 2009); it only shows when the earlier quality was lower.
* Resampling: periodic correlations left by interpolation, found as a peak in
  the spectrum of a fixed linear predictor's residue (Kirchner, "Fast and
  reliable resampling detection by spectral analysis of fixed linear
  predictor residue", ACM MM&Sec 2008). Upscaling by s puts the peak at
  frequency frac(1 / s), folded into [0, 0.5]. Downscaling and strong JPEG
  compression after resampling usually erase it.
* Metadata: format, chroma subsampling, progressive coding, EXIF software,
  camera and dates.

Absence of a clue is not evidence of absence; the report says which checks
cannot see a step (for example downscaling).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import jpeg as J

STRIPS = 16


# JPEG block grid -------------------------------------------------------------


def _boundary_strength(gray: np.ndarray) -> np.ndarray:
    """|step| across boundary k|k+1 minus the mean |step| of its two neighbours.

    Column ``j`` of the result belongs to the boundary after pixel ``j + 1``.
    Smooth gradients cancel, and a strong grid lowers (not raises) the value
    at the phases next to it, so an aligned last compression does not leak a
    fake shifted grid.
    """
    a = np.abs(np.diff(gray.astype(np.float64), axis=1))
    return a[:, 1:-1] - 0.5 * (a[:, :-2] + a[:, 2:])


@dataclass
class AxisGrid:
    offset: int  # first block starts at this pixel (0 = aligned)
    agreement: float  # share of strips whose strongest phase is the same
    ratio: float  # 1 + (strongest phase - median phase) / mean |step|
    profile: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(8))

    @property
    def present(self) -> bool:
        # 8+ of 16 strips agreeing by chance: binomial tail about 1e-4 per phase
        return self.agreement >= 0.5 and self.ratio >= 1.05


def _steps(gray: np.ndarray) -> np.ndarray:
    """|horizontal step| between neighbours: int16 (exact) for 8 bit input."""
    t = np.int16 if gray.dtype == np.uint8 else np.float64
    return np.abs(np.diff(np.asarray(gray, t), axis=1))


def _phase_sums(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row sums of :func:`_boundary_strength` over the boundaries of each
    phase, and how many boundaries each phase has, from strided views of the
    steps ``a`` (no per phase copies of a 48 MP array)."""
    h, n = a.shape[0], a.shape[1] - 2  # n boundary columns
    sums = np.zeros((h, 8))
    counts = np.zeros(8, np.int64)
    for p in range(8):
        s = (p - 1) % 8  # boundary column j has phase (j + 1) % 8
        if s >= n:
            continue
        counts[p] = len(range(s, n, 8))
        mid = a[:, 1 + s : n + 1 : 8].sum(axis=1, dtype=np.float64)
        side = a[:, s:n:8].sum(axis=1, dtype=np.float64) + a[:, 2 + s : n + 2 : 8].sum(axis=1, dtype=np.float64)
        sums[:, p] = mid - 0.5 * side
    return sums, counts


def _axis_grid(gray: np.ndarray, exclude_phase: int | None = None) -> AxisGrid:
    a = _steps(gray)
    sums, counts = _phase_sums(a)
    phases = [p for p in range(8) if p != exclude_phase]
    safe = np.maximum(counts, 1)
    prof = np.where(counts > 0, sums.sum(axis=0) / (sums.shape[0] * safe), 0.0)
    best = max(phases, key=lambda p: prof[p])
    votes = []
    for rows in np.array_split(np.arange(sums.shape[0]), STRIPS):
        sub = np.where(counts > 0, sums[rows].sum(axis=0) / (max(len(rows), 1) * safe), 0.0)[phases]
        votes.append(phases[int(np.argmax(sub))])
    agreement = float(np.mean(np.array(votes) == best))
    # profile values can be negative: compare the peak's lead over the median
    # phase with the typical step size instead of taking a plain ratio
    lead = prof[best] - np.median(prof[phases])
    ratio = float(1 + lead / max(float(a.sum(dtype=np.float64)) / max(a.size, 1), 1e-12))
    return AxisGrid((best + 1) % 8, agreement, ratio, prof)


@dataclass
class GridResult:
    y: AxisGrid
    x: AxisGrid

    @property
    def present(self) -> bool:
        return self.y.present and self.x.present

    @property
    def offset(self) -> tuple[int, int]:
        return self.y.offset, self.x.offset

    @property
    def aligned(self) -> bool:
        return self.offset == (0, 0)


def block_grid(gray: np.ndarray, exclude_aligned: bool = False) -> GridResult:
    """Strongest 8x8 grid; with ``exclude_aligned`` the strongest other than (0, 0).

    Excluding the aligned phase finds an earlier, shifted grid hidden under the
    last compression's grid. Phase 7 is the boundary of an aligned grid.
    """
    ex = 7 if exclude_aligned else None
    return GridResult(_axis_grid(gray.T, ex), _axis_grid(gray, ex))


# Resampling ------------------------------------------------------------------

_PREDICTOR = np.array([[-0.25, 0.5, -0.25], [0.5, 0, 0.5], [-0.25, 0.5, -0.25]])


@dataclass
class AxisPeak:
    frequency: float
    ratio: float  # peak magnitude over the median of the spectrum


@dataclass
class ResampleResult:
    y: AxisPeak
    x: AxisPeak

    @property
    def strength(self) -> str:
        agree = abs(self.y.frequency - self.x.frequency) < 0.01
        low = min(self.y.ratio, self.x.ratio)
        if agree and low >= 25:
            return "strong"
        if agree and low >= 12:
            return "weak"
        return "none"

    def scale_candidates(self) -> list[float]:
        """Upscaling factors whose interpolation period matches the peak."""
        f = (self.y.frequency + self.x.frequency) / 2
        out = {round(1 / (1 - f), 3)}
        if f > 0.02:
            out.add(round(1 / f, 3))
        return sorted(out)


def _axis_peak(p: np.ndarray, axis: int) -> AxisPeak:
    prof = p.mean(axis=axis, dtype=np.float64)
    prof = (prof - prof.mean()) * np.hanning(len(prof))
    mag = np.abs(np.fft.rfft(prof))
    freqs = np.fft.rfftfreq(len(prof))
    keep = freqs > 0.02
    for k in range(1, 5):  # JPEG block harmonics (and their spread) are not resampling
        keep &= np.abs(freqs - k / 8) > max(0.008, 2.0 / len(prof))
    if not keep.any():
        return AxisPeak(0.0, 0.0)
    i = int(np.argmax(mag[keep]))
    return AxisPeak(float(freqs[keep][i]), float(mag[keep][i] / max(np.median(mag[keep]), 1e-12)))


def resampling(gray: np.ndarray) -> ResampleResult:
    g = np.asarray(gray, np.float32)
    e = cv.subtract(g, cv.filter2D(g, -1, _PREDICTOR.astype(np.float32), borderType=cv.BORDER_REFLECT))
    # Kirchner's p map with lambda = sigma = 1, tau = 2 (its mean cancels in _axis_peak)
    p = cv.exp(-cv.multiply(e, e))
    return ResampleResult(_axis_peak(p, 1), _axis_peak(p, 0))


# Double compression ----------------------------------------------------------


def earlier_quality(image: np.ndarray, last: int | None) -> tuple[int | None, float]:
    """Second dip in the recompression curve, away from the last quality."""
    c = J.loss_curve(image, normalize=False)
    best, best_ratio = None, 1.0
    for i in range(1, 99):
        q = i + 1
        # a ghost of an earlier compression only shows below the last quality
        if last is not None and q > last - 3:
            continue
        ratio = J.dip_ratio(c, i)
        if ratio > best_ratio:
            best, best_ratio = q, ratio
    if best_ratio < 1.3:
        return None, float(best_ratio)
    return best, float(best_ratio)


# Metadata --------------------------------------------------------------------

SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


def file_facts(path: str) -> dict:
    facts: dict = {"format": None}
    try:
        from PIL import Image, JpegImagePlugin

        with Image.open(path) as im:
            facts["format"] = im.format
            facts["size"] = im.size
            facts["mode"] = im.mode
            if im.format in ("JPEG", "MPO"):
                facts["subsampling"] = SUBSAMPLING.get(JpegImagePlugin.get_sampling(im))
                facts["progressive"] = bool(im.info.get("progressive") or im.info.get("progression"))
            exif = im.getexif()
            names = {0x010F: "make", 0x0110: "model", 0x0131: "software", 0x0132: "datetime"}
            for tag, key in names.items():
                if tag in exif and str(exif[tag]).strip():
                    facts[key] = str(exif[tag]).strip("\x00 ")
            sub = exif.get_ifd(0x8769)  # Exif IFD
            for tag, key in {0x9003: "datetime_original", 0x9004: "datetime_digitized"}.items():
                if tag in sub and str(sub[tag]).strip():
                    facts[key] = str(sub[tag]).strip("\x00 ")
        with open(path, "rb") as f:
            from gui.sherloq_app.core.metadata import exif_thumbnail

            facts["has_thumbnail"] = exif_thumbnail(f.read()) is not None
    except Exception as e:  # noqa: BLE001
        facts["error"] = str(e)
    return facts


# Timeline --------------------------------------------------------------------


@dataclass
class Step:
    title: str
    detail: str
    strength: str  # "fact", "strong", "moderate", "weak" or "unknown"


@dataclass
class History:
    steps: list[Step]
    blind: list[str]  # what these checks cannot see
    facts: dict


def _grid_text(g: GridResult) -> str:
    return (
        f"8x8 grid starting at row {g.offset[0]}, column {g.offset[1]} "
        f"({g.y.agreement:.0%} / {g.x.agreement:.0%} of strips agree)"
    )


def _grid_strength(g: GridResult) -> str:
    return "strong" if min(g.y.agreement, g.x.agreement) >= 0.75 else "moderate"


def reconstruct(image: np.ndarray, path: str | None = None) -> History:
    """Ordered steps: capture, earlier compression, crop, resize, final save."""
    gray = image if image.ndim == 2 else cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    facts = file_facts(path) if path else {"format": None}
    is_jpeg = facts.get("format") in ("JPEG", "MPO")
    steps: list[Step] = []
    blind = [
        "Downscaling leaves almost no periodic trace; a downscaled photo looks unresampled.",
        "Crops by multiples of 8 pixels keep the JPEG grid aligned and cannot be seen.",
    ]

    camera = " ".join(v for v in (facts.get("make"), facts.get("model")) if v)
    when = facts.get("datetime_original") or facts.get("datetime")
    if camera or when:
        what = ", ".join(v for v in (camera, when and f"at {when}") if v)
        steps.append(Step("Captured", f"{what} (EXIF, editable)", "fact"))

    # last save (JPEG files) and earlier compression evidence
    last_q, last_detail = None, ""
    dq_result = None
    if is_jpeg:
        tables = J.file_tables(path)
        if tables:
            last_q, err = J.ijg_quality_from_tables(tables[0], tables.get(1))
            if err == 0:
                last_detail = f"quality {last_q} with standard libjpeg tables (OpenCV, Pillow, GIMP and many apps)"
            else:
                last_detail = (
                    f"custom tables, closest to libjpeg quality {last_q} (mean deviation {err:.1f}); "
                    "typical of camera firmware and some editors"
                )
        hidden = block_grid(gray, exclude_aligned=True)
        earlier_grid = hidden if hidden.present else None
        q1, q1_ratio = earlier_quality(image, last_q)
        if tables and earlier_grid is None:
            from gui.sherloq_app.core import dq

            dq_result = dq.analyse(image, tables[0])
            if dq_result.detected:
                q1 = dq_result.first_quality
    else:
        grid = block_grid(gray)
        earlier_grid = grid if grid.present else None
        q1, q1_ratio = J.quality_from_pixels(image)  # any JPEG trace in a non JPEG file is earlier

    if earlier_grid is not None and not earlier_grid.aligned and q1 is None:
        # cut the image so the earlier grid starts at (0, 0); recompressing the
        # realigned pixels then shows that compression's quality as a dip
        oy, ox = earlier_grid.offset
        realigned = np.ascontiguousarray(image[oy:, ox:])
        if is_jpeg:
            q1, q1_ratio = earlier_quality(realigned, None)
        else:
            q1, q1_ratio = J.quality_from_pixels(realigned)

    if earlier_grid is not None or q1 is not None:
        detail = []
        strength = _grid_strength(earlier_grid) if earlier_grid is not None else "moderate"
        if dq_result is not None and dq_result.detected:
            lo, hi = dq_result.quality_range
            detail.append(
                f"aligned double quantization in {dq_result.traced} of {len(dq_result.fits)} DCT frequencies, "
                f"first quality {lo if lo == hi else f'{lo} to {hi}'}"
            )
            strength = "strong"
        elif q1 is not None:
            detail.append(f"recompression dip at quality {q1} (depth {q1_ratio:.2f})")
        if earlier_grid is not None:
            detail.append(_grid_text(earlier_grid))
        title = "Compressed as JPEG" + (f" at about quality {q1}" if q1 else "")
        if is_jpeg:
            title += " before the last save"
        steps.append(Step(title, "; ".join(detail), strength))

    if earlier_grid is not None and not earlier_grid.aligned:
        oy, ox = earlier_grid.offset
        steps.append(
            Step(
                "Cropped",
                f"the earlier JPEG grid is shifted, so {oy} px (plus a multiple of 8) were removed from the top "
                f"and {ox} px (plus a multiple of 8) from the left after that compression",
                _grid_strength(earlier_grid),
            )
        )

    rs = resampling(gray)
    if rs.strength != "none":
        cands = " or ".join(f"{s:g}x" for s in rs.scale_candidates())
        steps.append(
            Step(
                "Resized (upscaled)",
                f"interpolation peak at frequency {rs.y.frequency:.3f} (rows) / {rs.x.frequency:.3f} (columns), "
                f"{min(rs.x.ratio, rs.y.ratio):.0f} times the spectrum median; consistent with {cands} upscaling",
                rs.strength,
            )
        )

    if is_jpeg:
        parts = [last_detail] if last_detail else []
        if facts.get("subsampling"):
            parts.append(f"chroma {facts['subsampling']}")
        if facts.get("progressive"):
            parts.append("progressive")
        steps.append(Step("Saved as JPEG", ", ".join(parts), "fact"))
        if q1 is None and earlier_grid is None:
            blind.append("An earlier compression at a quality equal to or above the last one leaves almost no trace.")
    elif facts.get("format"):
        steps.append(Step(f"Saved as {facts['format']}", f"{facts['format']} file, lossless", "fact"))
    if facts.get("software"):
        steps.append(Step("Last written by", f"{facts['software']} (EXIF Software tag, editable)", "fact"))
    return History(steps, blind, facts)


def as_text(history: History) -> str:
    lines = []
    for i, s in enumerate(history.steps, 1):
        lines.append(f"{i}. {s.title} [{s.strength}]: {s.detail}")
    if history.blind:
        lines.append("")
        lines.append("Not visible to these checks:")
        lines.extend(f"* {b}" for b in history.blind)
    return "\n".join(lines)


def main(argv=None):  # pragma: no cover, thin CLI
    import sys

    paths = argv if argv is not None else sys.argv[1:]
    for p in paths:
        img = cv.imread(p, cv.IMREAD_COLOR)
        if img is None:
            print(f"{p}: unreadable")
            continue
        print(f"{os.path.basename(p)}\n{as_text(reconstruct(img, p))}\n")


if __name__ == "__main__":  # pragma: no cover
    main()
