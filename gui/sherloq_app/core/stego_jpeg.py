"""Steganalysis of JPEG files: messages in the quantized DCT coefficients.

JPEG hiding tools change the quantized DCT coefficients, not the pixels. The
coefficients are recovered from the decoded luminance and the file's own
quantization table (the DCT of a decoded block divided by the table lands
within a small fraction of the integers the file stores; the error is
reported). Two classic attacks then apply:

* JSteg and similar tools replace the LSB of every coefficient other than 0
  and 1, which evens out the pairs (2k, 2k + 1) of the coefficient histogram:
  Westfeld and Pfitzmann's chi square attack (Information Hiding 1999), run
  over the blocks in file order, shows how far the message reaches.
* F5 decrements the magnitude of coefficients instead, which moves counts
  toward zero. J. Fridrich, M. Goljan and D. Hogea, "Steganalysis of JPEG
  images: breaking the F5 algorithm" (Information Hiding 2002), estimate the
  cover histogram by calibration: crop 4 pixels to break the block grid and
  compress again with the same table. A least squares fit of the stego
  histogram to the calibrated one gives beta, the share of nonzero AC
  coefficients changed.

Embedding that preserves the histogram (OutGuess corrections, model based
and adaptive modern methods) is not detected.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from gui.sherloq_app.core.stego_lsb import pair_chi_square, sequential_extent

MODES = ((0, 1), (1, 0), (1, 1))  # low frequency AC modes F5 analysis uses
BETA_FLAG = 0.08  # F5 beta above this: possible F5 embedding (clean images reach about 0.06)
BETA_STRONG = 0.15
STEPS = 100


def luminance(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        return img.astype(np.float32)
    b, g, r = (img[:, :, i].astype(np.float32) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def _dct_blocks(y: np.ndarray) -> np.ndarray:
    h, w = y.shape[0] // 8 * 8, y.shape[1] // 8 * 8
    blocks = (y[:h, :w] - 128).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    flat = np.ascontiguousarray(blocks.reshape(-1, 8), np.float32)
    # 2D DCT of every block as row and column transforms of the stacked blocks
    rows = cv.dct(flat, flags=cv.DCT_ROWS).reshape(-1, 8, 8)
    cols = cv.dct(np.ascontiguousarray(rows.transpose(0, 2, 1).reshape(-1, 8)), flags=cv.DCT_ROWS)
    return cols.reshape(-1, 8, 8).transpose(0, 2, 1)


def coefficients(y: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantized coefficients (blocks, 8, 8) in raster block order and the mean
    distance of the unrounded values from the integers (0 = exact, 0.25 = none)."""
    d = _dct_blocks(y) / np.asarray(table, np.float32)[None]
    q = np.rint(d)
    return q.astype(np.int32), float(np.abs(d - q).mean())


def jsteg_curve(coef: np.ndarray, steps: int = STEPS) -> np.ndarray:
    """Chi square probability of embedding over the first 1/steps, 2/steps, ...
    of the blocks, on AC coefficients other than 0 and 1."""
    ac = coef.reshape(len(coef), 64)[:, 1:]
    edges = np.linspace(0, len(ac), steps + 1).astype(int)
    hist = np.zeros(2048, np.int64)
    out = np.zeros(steps)
    for i in range(steps):
        part = ac[edges[i] : edges[i + 1]].ravel()
        part = part[(part != 0) & (part != 1)]
        hist += np.bincount(np.clip(part, -1024, 1023) + 1024, minlength=2048)
        out[i] = pair_chi_square(hist)
    return out


def _mode_hist(coef: np.ndarray, mode: tuple[int, int], top: int = 3) -> np.ndarray:
    a = np.abs(coef[:, mode[0], mode[1]])
    return np.bincount(np.minimum(a, top), minlength=top + 1)[:top].astype(np.float64)


def f5_beta(coef: np.ndarray, cal: np.ndarray) -> tuple[float, list[float]]:
    """F5 beta estimate (share of nonzero AC coefficients changed) from the
    coefficients and those of the calibrated image (cropped by 4 pixels and
    quantized again), averaged over the low frequency modes, and the per mode values."""
    betas = []
    for mode in MODES:
        H = _mode_hist(coef, mode)
        h = _mode_hist(cal, mode) * (len(coef) / max(len(cal), 1))
        den = h[1] ** 2 + (h[2] - h[1]) ** 2
        if den <= 0:
            continue
        betas.append(float((h[1] * (H[0] - h[0]) + (H[1] - h[1]) * (h[2] - h[1])) / den))
    return (float(np.mean(betas)) if betas else 0.0), betas


@dataclass
class JpegStegoReport:
    quality_note: str
    error: float  # coefficient recovery error
    error_off: float  # the same 4 pixels off the grid (what no JPEG history gives)
    blocks: int
    nonzero_ac: int
    jsteg: np.ndarray
    beta: float
    betas: list[float]
    usable_ac: int  # AC coefficients other than 0 and 1 (JSteg capacity in bits)

    @property
    def reliable(self) -> bool:
        """The coefficients sit on integers on the 8 pixel grid and not 4 pixels off it."""
        return self.error < 0.5 * self.error_off

    @property
    def jsteg_p(self) -> float:
        return float(self.jsteg[-1]) if len(self.jsteg) else 0.0

    @property
    def jsteg_extent(self) -> float:
        return sequential_extent(self.jsteg)

    def summary(self) -> str:
        parts = [
            f"{self.blocks:,} luminance blocks, {self.nonzero_ac:,} nonzero AC coefficients; {self.quality_note} "
            f"Coefficient recovery error {self.error:.3f} on the grid, {self.error_off:.3f} off it (0 = exact)."
        ]
        if not self.reliable:
            parts.append(
                "<b>The coefficients could not be recovered</b>: the image is not the decoded JPEG it seems to be "
                "(resized, edited, cropped off the 8 pixel grid, or quality near 100). The results below mean little."
            )
        ext = self.jsteg_extent
        if ext >= 0.05:
            parts.append(
                f"<b>JSteg style LSB embedding found</b>: the coefficient pairs are evened out over the first "
                f"{ext * 100:.0f}% of the blocks, about {int(ext * self.usable_ac / 8):,} bytes."
            )
        else:
            parts.append(f"No JSteg style embedding (chi square p = {self.jsteg_p:.2f}).")
        b = self.beta
        modes = ", ".join(f"{x:.3f}" for x in self.betas)
        if b >= BETA_FLAG:
            label = "F5 embedding found" if b >= BETA_STRONG else "Possible F5 style embedding"
            parts.append(
                f"<b>{label}</b>: calibration puts beta at {b:.3f} (modes {modes}): about "
                f"{int(b * self.nonzero_ac):,} coefficients shrunk toward zero. Double compression also raises beta"
                + (", and so does the JSteg embedding above." if ext >= 0.05 else ".")
            )
        else:
            parts.append(f"No F5 style shrinkage (beta {b:.3f}, modes {modes}; clean images stay near 0).")
        return "<br>".join(parts)


def analyse(image: np.ndarray, table: np.ndarray | None = None, quality_note: str = "") -> JpegStegoReport:
    """``table``: the file's luminance table (natural order); estimated from the
    pixels when None."""
    if table is None:
        from gui.sherloq_app.core.jpeg import get_tables, quality_from_pixels

        q, _ = quality_from_pixels(np.asarray(image))
        if q is None:
            q = 75
            quality_note = "no quantization table and no JPEG history found, quality 75 assumed."
        else:
            quality_note = quality_note or f"table of quality {q} estimated from the pixels."
        table = get_tables(q)[:, :, 0]
    y = luminance(image)
    coef, err = coefficients(y, table)
    cal, err_off = coefficients(y[4:, 4:], table)
    ac = coef.reshape(len(coef), 64)[:, 1:]
    beta, betas = f5_beta(coef, cal)
    return JpegStegoReport(
        quality_note or "the file's own table.",
        err,
        err_off,
        len(coef),
        int(np.count_nonzero(ac)),
        jsteg_curve(coef),
        beta,
        betas,
        int(np.count_nonzero((ac != 0) & (ac != 1))),
    )
