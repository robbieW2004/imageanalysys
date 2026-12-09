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

* OutGuess embeds like JSteg in randomly chosen coefficients, then corrects
  the histogram with spare coefficients, which defeats the chi square
  attack. J. Fridrich, M. Goljan and D. Hogea, "Attacking the OutGuess"
  (ACM Multimedia and Security Workshop 2002), use the spatial side instead:
  the changes add discontinuities across the 8x8 block borders, and a
  second embedding at full capacity adds less of them to an image that
  already holds a message. Blockiness B is measured on the image (S), on the
  image with a simulated full OutGuess embedding (S1), and on the same two
  for the calibrated image (C, C1, cropped by 4 pixels and quantized again):
  1 - (B_S1 - B_S) / (B_C1 - B_C) is about 0 for a clean image and grows with
  the message.

Model based and adaptive modern methods (J-UNIWARD, UERD, nsF5) are not
detected.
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
OG_FLAG = 0.3  # OutGuess score above this: possible OutGuess (1% of clean simulated covers reach it)
OG_STRONG = 0.5
OG_FULL = 0.9  # score of a message at full OutGuess capacity (simulated, quality 50 to 90; half capacity 0.45)
OG_MIN_SLOPE = 0.015  # relative blockiness increase of a full embedding below this: too textured to tell
OG_MAX_ERROR = 0.15  # coefficient recovery error above this: the attack is not run
OG_MAX_SIDE = 1536  # the OutGuess attack runs on a central crop at most this big
OG_SEEDS = (1, 2, 3)


def luminance(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        return img.astype(np.float32)
    b, g, r = (img[:, :, i].astype(np.float32) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def file_luma(filename: str) -> np.ndarray | None:
    """The luminance plane exactly as the JPEG decoder produces it, before any
    color conversion (None for other files). Coefficients recover closer to
    the integers from it than from a luminance computed from decoded RGB."""
    try:
        from PIL import Image

        with Image.open(filename) as im:
            if im.format not in ("JPEG", "MPO"):  # MPO: camera JPEG with a preview
                return None
            if im.mode in ("RGB", "YCbCr"):
                im.draft("YCbCr", im.size)
                if im.mode != "YCbCr":
                    return None
            elif im.mode != "L":
                return None
            a = np.asarray(im)
    except Exception:
        return None
    return (a[:, :, 0] if a.ndim == 3 else a).astype(np.float32)


def file_coefficients(filename: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The luminance coefficients exactly as the file stores them, for the
    blocks lying fully inside the image ((rows, columns, 8, 8), natural
    order), and their quantization table; None for progressive, arithmetic
    coded and other files. Recovering them from decoded pixels is close but
    not exact, and on large files the chi square attack is sensitive enough
    for the difference to hide a JSteg message."""
    from gui.sherloq_app.core import jpeg_codec

    try:
        with open(filename, "rb") as f:
            j = jpeg_codec.read(f.read())
    except (OSError, jpeg_codec.JpegCodecError, ValueError, IndexError, KeyError):
        return None
    rows, cols = j.visible_blocks(0)
    table = j.tables.get(j.luma.tq)
    if table is None or rows == 0 or cols == 0:
        return None
    return j.luma.coef[:rows, :cols].copy(), table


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


def _idct_blocks(coef: np.ndarray, table: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Pixels (rounded and clipped as a decoder does) from raster ordered
    quantized coefficients (blocks, 8, 8)."""
    d = np.ascontiguousarray((coef * np.asarray(table, np.float32)[None]).astype(np.float32).reshape(-1, 8))
    rows = cv.idct(d, flags=cv.DCT_ROWS).reshape(-1, 8, 8)
    cols = cv.idct(np.ascontiguousarray(rows.transpose(0, 2, 1).reshape(-1, 8)), flags=cv.DCT_ROWS)
    bh, bw = shape[0] // 8, shape[1] // 8
    px = cols.reshape(bh, bw, 8, 8).transpose(0, 3, 1, 2).reshape(bh * 8, bw * 8) + 128
    return np.clip(np.rint(px), 0, 255)


def blockiness(p: np.ndarray) -> float:
    """Mean absolute difference across the 8x8 block borders (rows and columns)."""
    p = np.asarray(p, np.float32)
    r = np.abs(p[7:-1:8, :] - p[8::8, :])
    c = np.abs(p[:, 7:-1:8] - p[:, 8::8])
    return float((r.sum() + c.sum()) / max(r.size + c.size, 1))


def outguess_capacity(values: np.ndarray) -> float:
    """Share of the usable coefficients OutGuess can embed in while keeping
    every LSB pair correctable."""
    v = np.clip(values, -1024, 1023) + 1024
    h = np.bincount(v, minlength=2048).reshape(-1, 2).astype(np.float64)
    big, small = h.max(1), h.min(1)
    ok = big + small >= 20
    if not ok.any():
        return 0.5
    return float(min(0.5, (2 * small[ok] / (big[ok] + small[ok])).min()))


def outguess_embed(coef: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Simulated OutGuess 0.2: random LSB embedding in AC coefficients other
    than 0 and 1, then histogram corrections with the spare coefficients.
    ``rate`` is the share of the maximum message: the share of the usable
    coefficients that still leaves enough spare ones to correct every pair
    (2S / (L + S) for pair counts L and S, at most a half)."""
    flat = coef.reshape(-1).copy()
    isac = (np.arange(flat.size) % 64) != 0
    usable = np.flatnonzero(isac & (flat != 0) & (flat != 1))
    pos = rng.permutation(usable)
    n = int(rate * outguess_capacity(flat[usable]) * len(usable))
    emb, spare = pos[:n], pos[n:]
    v = flat[emb]
    new = (v & ~1) | rng.integers(0, 2, n)  # the value's own LSB: pairs (2k, 2k + 1), -1 pairs with -2
    flat[emb] = new
    ch = new != v
    # net change of every coefficient value, then the same number of spare
    # coefficients of a value in surplus move to its LSB partner
    gained = np.unique(new[ch], return_counts=True)
    lost = dict(zip(*np.unique(v[ch], return_counts=True)))
    sv = flat[spare]
    free = np.ones(len(sv), bool)
    for val, cnt in zip(*gained):
        d = int(cnt) - int(lost.get(val, 0))
        if d <= 0:
            continue
        cand = np.flatnonzero(free & (sv == val))
        if not len(cand):
            continue
        pick = rng.choice(cand, min(d, len(cand)), replace=False)
        sv[pick] = int(val) ^ 1
        free[pick] = False
    flat[spare] = sv
    return flat.reshape(coef.shape)


def outguess_score(y: np.ndarray, table: np.ndarray, seeds=OG_SEEDS) -> tuple[float, float, float]:
    """Fridrich, Goljan and Hogea's OutGuess attack: the score (about 0 clean,
    close to the share of the capacity used, OG_FULL at full capacity), the relative blockiness slope of the
    calibrated image (how much a full embedding adds) and the spread of the
    score over the simulation seeds."""
    h, w = y.shape
    if max(h, w) > OG_MAX_SIDE:
        top = (max(h - OG_MAX_SIDE, 0) // 2) // 8 * 8
        left = (max(w - OG_MAX_SIDE, 0) // 2) // 8 * 8
        y = y[top : top + OG_MAX_SIDE, left : left + OG_MAX_SIDE]
    y = y[: y.shape[0] // 8 * 8, : y.shape[1] // 8 * 8]
    yc = y[4:, 4:]
    yc = yc[: yc.shape[0] // 8 * 8, : yc.shape[1] // 8 * 8]
    if min(yc.shape) < 64:
        return 0.0, 0.0, 0.0
    coef, _ = coefficients(y, table)
    cal, _ = coefficients(yc, table)
    bs = blockiness(_idct_blocks(coef, table, y.shape))
    bc = blockiness(_idct_blocks(cal, table, yc.shape))
    scores, slopes = [], []
    for s in seeds:
        bs1 = blockiness(_idct_blocks(outguess_embed(coef, 1.0, np.random.default_rng(s)), table, y.shape))
        bc1 = blockiness(_idct_blocks(outguess_embed(cal, 1.0, np.random.default_rng(s)), table, yc.shape))
        slopes.append((bc1 - bc) / max(bc, 1e-6))
        if bc1 - bc > 1e-6:
            scores.append(1 - (bs1 - bs) / (bc1 - bc))
    if not scores:
        return 0.0, float(np.mean(slopes)), 0.0
    return float(np.mean(scores)), float(np.mean(slopes)), float(np.std(scores))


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
    og_score: float = 0.0
    og_slope: float = 0.0
    og_spread: float = 0.0

    @property
    def og_measurable(self) -> bool:
        return self.og_slope >= OG_MIN_SLOPE and self.error <= OG_MAX_ERROR

    @property
    def og_share(self) -> float:
        """Rough message length as a share of the OutGuess capacity."""
        return float(np.clip(self.og_score / OG_FULL, 0, 1))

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
        o = self.og_score
        if not self.og_measurable:
            why = (
                f"the coefficients are not recovered closely enough (error {self.error:.3f})"
                if self.error > OG_MAX_ERROR
                else f"a full simulated embedding barely changes the block borders (+{self.og_slope * 100:.1f}%), "
                "the image is too textured or too finely quantized"
            )
            parts.append(f"OutGuess blockiness attack not applicable: {why}.")
        elif o >= OG_FLAG:
            label = "OutGuess style embedding found" if o >= OG_STRONG else "Possible OutGuess style embedding"
            parts.append(
                f"<b>{label}</b>: blockiness score {o:.2f} (seed spread {self.og_spread:.2f}; clean below "
                f"{OG_FLAG}, full capacity about {OG_FULL}), a message of roughly {self.og_share * 100:.0f}% of the "
                f"OutGuess capacity, about {int(self.og_share * self.usable_ac / 16):,} bytes. Any LSB embedding "
                f"in the coefficients raises this score"
                + (", including the JSteg embedding above." if ext >= 0.05 else ".")
            )
        else:
            parts.append(f"No OutGuess style block border increase (score {o:.2f}; clean images stay below {OG_FLAG}).")
        return "<br>".join(parts)


def analyse(
    image: np.ndarray,
    table: np.ndarray | None = None,
    quality_note: str = "",
    y: np.ndarray | None = None,
    exact: np.ndarray | None = None,
) -> JpegStegoReport:
    """``table``: the file's luminance table (natural order); estimated from the
    pixels when None. ``y``: the decoder's own luminance plane (file_luma),
    used instead of the luminance of ``image`` when given (it also ignores
    the EXIF orientation, which the coefficients do not follow). ``exact``:
    the file's own luminance coefficients (file_coefficients), used instead
    of recovering them from the pixels for the JSteg chi square attack. The
    F5 and OutGuess attacks keep the recovered coefficients: their calibrated
    reference comes from the pixels too, and exact coefficients on one side
    only add a bias (on 102 clean camera files exact coefficients raised the
    F5 false flags from 7 to 9 and the OutGuess ones from 2 to 6)."""
    if table is None:
        from gui.sherloq_app.core.jpeg import get_tables, quality_from_pixels

        q, _ = quality_from_pixels(np.asarray(image))
        if q is None:
            q = 75
            quality_note = "no quantization table and no JPEG history found, quality 75 assumed."
        else:
            quality_note = quality_note or f"table of quality {q} estimated from the pixels."
        table = get_tables(q)[:, :, 0]
    if y is None:
        y = luminance(image)
    coef, err = coefficients(y, table)
    cal, err_off = coefficients(y[4:, 4:], table)
    beta, betas = f5_beta(coef, cal)
    if exact is not None:
        grid = np.asarray(exact)
        rows, cols = min(grid.shape[0], y.shape[0] // 8), min(grid.shape[1], y.shape[1] // 8)
        coef = grid[:rows, :cols].reshape(-1, 8, 8).astype(np.int32)
        err = 0.0
        quality_note = (quality_note + " " if quality_note else "") + (
            "Coefficients read from the file itself (exact) for the JSteg test."
        )
    ac = coef.reshape(len(coef), 64)[:, 1:]
    og, slope, spread = outguess_score(y, table)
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
        og,
        slope,
        spread,
    )
