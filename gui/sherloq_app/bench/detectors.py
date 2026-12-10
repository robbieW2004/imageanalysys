"""Adapters from Sherloq tool algorithms to per pixel score maps.

Every detector maps a BGR uint8 image to ``(score_map, image_score)``:

* ``score_map``: float array with the image's height and width, higher means
  more suspicious.
* ``image_score``: one number per image, higher means more likely forged.

Most tools show a picture for a human to interpret, so turning that picture
into a score needs a rule. Each adapter states its rule. The tool parameters
are the GUI defaults, so results describe what a user gets out of the box.
Heavy dependencies (torch, xgboost) are imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2 as cv
import numpy as np
from scipy.ndimage import uniform_filter

from gui.sherloq_app.core import forensics


@dataclass
class Detector:
    name: str
    tool: str
    rule: str
    run: Callable[[np.ndarray], tuple[np.ndarray, float]]
    needs: tuple = ()  # optional modules (gui/sherloq_app/optional.py)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _upsample(grid: np.ndarray, shape: tuple[int, int], cell: int) -> np.ndarray:
    """Nearest neighbour expansion of a block grid to the image size."""
    big = np.kron(grid, np.ones((cell, cell), grid.dtype))
    out = np.zeros(shape, np.float32)
    h, w = min(shape[0], big.shape[0]), min(shape[1], big.shape[1])
    out[:h, :w] = big[:h, :w]
    if h < shape[0]:
        out[h:, :] = out[h - 1 : h, :]
    if w < shape[1]:
        out[:, w:] = out[:, w - 1 : w]
    return out


def robust_peak(score: np.ndarray) -> float:
    """Image score: how far the 99.5th percentile stands above the bulk.

    (p99.5 - median) / (1.4826 * MAD); a map with an outlying region scores high.
    """
    flat = score.ravel()
    med = np.median(flat)
    mad = 1.4826 * np.median(np.abs(flat - med))
    return float((np.percentile(flat, 99.5) - med) / (mad + 1e-9))


def _deviation(values: np.ndarray) -> np.ndarray:
    """Absolute distance from the image median (both directions are suspicious)."""
    return np.abs(values - np.median(values))


# Detectors ------------------------------------------------------------------


def ela(img):
    score = uniform_filter(forensics.ela_map(img, 75), size=8)
    return score, robust_peak(score)


def wavelet_noise(img):
    grid = forensics.wavelet_noise_map(_gray(img), 8)
    # each grid cell covers 8 wavelet coefficients = 16 image pixels
    score = _upsample(_deviation(np.log(grid + 1e-3)), img.shape[:2], 16)
    return score, robust_peak(score)


def noiseprint(img):
    from gui.noiseprint.noiseprint import genNoiseprint
    from gui.noiseprint.noiseprint_blind import genMappFloat, noiseprint_blind_post
    from gui.sherloq_app.core.jpeg import estimate_qf

    gray = _gray(img).astype(np.float32) / 255
    res = genNoiseprint(gray, estimate_qf(img), model_name="net")
    mapp, valid, r0, r1, size, _ = noiseprint_blind_post(res, gray)
    if mapp is None:
        return np.zeros(img.shape[:2], np.float32), 0.0
    score = genMappFloat(mapp, valid, r0, r1, size).astype(np.float32)
    return score, robust_peak(score)


GHOST_QUALITIES = list(range(50, 91, 5))  # tool defaults: 50..90 step 5


def jpeg_ghost(img):
    blk = forensics.ghost_blocks(img, GHOST_QUALITIES, 0, 0, 16)
    ghost_q = np.argmin(blk, axis=2).astype(np.float32)  # quality with the smallest difference
    dominant = np.bincount(ghost_q.astype(int).ravel()).argmax()
    score = _upsample(np.abs(ghost_q - dominant), img.shape[:2], 16)
    return score, robust_peak(score)


def minmax(img):
    low, high = forensics.minmax_extrema(_gray(img))
    density = uniform_filter((low | high).astype(np.float32), size=32)
    score = _deviation(density)
    return score, robust_peak(score)


_BOOSTER = None


def median_filter(img):
    global _BOOSTER
    import xgboost as xgb

    from gui.sherloq_app.paths import model_path

    if _BOOSTER is None:
        _BOOSTER = xgb.Booster()
        _BOOSTER.load_model(str(model_path("median_b64.json")))
    prob, var = forensics.median_probability(_gray(img), _BOOSTER, 64)
    prob = cv.medianBlur(prob.astype(np.float32), 3)  # tool default: filter on
    prob[var < 5] = 0  # tool default: flat blocks are not judged
    score = _upsample(prob, img.shape[:2], 64)
    return score, float(prob.max())


def copy_move(img):
    gray = _gray(img)
    kpts, desc, _ = forensics.detect_keypoints(gray, 0, 10)  # BRISK, response 90%
    matches = forensics.match_keypoints(desc, 20 / 100 * 255)  # matching 20%
    _, clusters = forensics.cluster_matches(kpts, matches, gray.shape, 0.15, 5)
    score = np.zeros(gray.shape, np.float32)
    n = 0
    for group in clusters:
        for m in group:
            for k in (kpts[m.queryIdx], kpts[m.trainIdx]):
                cv.circle(score, tuple(int(v) for v in k.pt), max(int(k.size), 8), 1.0, -1)
            n += 1
    if n:
        score = cv.GaussianBlur(score, (0, 0), 8)
    return score, float(n)


def illuminant(img):
    from gui.sherloq_app.core import illuminant as I

    if img.ndim != 3:
        return np.zeros(img.shape[:2], np.float32), 0.0
    score = I.score_map(img)
    return score, float(np.percentile(score, 99))


def cfa_traces(img):
    from gui.sherloq_app.core import cfa

    if img.ndim != 3:
        return np.zeros(img.shape[:2], np.float32), 0.0
    score = cfa.score_map(img, 32)
    return score, robust_peak(score)


def chromatic(img):
    from gui.sherloq_app.core import chromatic as C

    if img.ndim != 3:
        return np.zeros(img.shape[:2], np.float32), 0.0
    score = C.score_map(img, 96)
    return score, float(score.max())


def spectral(img):
    from gui.sherloq_app.core import spectrum as SP

    score = SP.score_map(img)
    return score, robust_peak(score)


def jpeg_dimples(img):
    from gui.sherloq_app.core import dimples

    score = dimples.score_map(img)
    return score, float(np.percentile(score, 99))  # mostly 0: a MAD based score would divide by 0


def noise_level(img):
    from gui.sherloq_app.core import nlf as N

    score = N.score_map(img)
    return score, float(np.percentile(score, 99))


def dense_copy_move(img):
    from gui.sherloq_app.core import copymove as CM

    cm = CM.analyse(img)
    labels = cm.label_image()
    score = np.zeros(labels.shape, np.float32)
    for p in cm.pairs:  # self-matching regions (repeating patterns) count half
        score[labels == p.region] = 0.5 if p.self_match else 1.0
    return score, cm.copied_share()


def jpeg_compat(img):
    from gui.sherloq_app.core import jpeg_compat as JC

    c = JC.analyse(img)
    score = JC.expand(c.incompatible, img.shape, c.origin)
    return score, float(c.incompatible.mean()) if c.jpeg_history else 0.0


def jpeg_grid(img):
    from gui.sherloq_app.core import jpeg_grid as JG

    score = JG.score_map(img)
    return score, float(np.percentile(score, 99))  # mostly 0: a MAD based score would divide by 0


def double_quant(img):
    from gui.sherloq_app.core import dq
    from gui.sherloq_app.core.jpeg import get_tables, quality_from_pixels

    q, _ = quality_from_pixels(img)  # the GUI reads the file's own table instead
    if q is None:
        return np.zeros(img.shape[:2], np.float32), 0.0
    res = dq.analyse(img, get_tables(q)[:, :, 0])
    score = dq.expand(res.block_map, img.shape[:2]).astype(np.float32)
    return score, float(res.gain)


def blur_consistency(img):
    from gui.sherloq_app.core import blur

    r = blur.analyse(img)
    return _upsample(r.blur_z, img.shape[:2], r.cell), float(np.percentile(r.blur_z, 99))


def sharpen_consistency(img):
    from gui.sherloq_app.core import blur

    r = blur.analyse(img)
    z = np.maximum(r.sharp_z, 0)
    return _upsample(z, img.shape[:2], r.cell), float(np.percentile(z, 99))


DETECTORS: dict[str, Detector] = {
    d.name: d
    for d in [
        Detector("ela", "Error Level Analysis", "8x8 mean of the quality 75 ELA response", ela),
        Detector("wavelet_noise", "Wavelet Blocking", "|log noise level - median| per block", wavelet_noise),
        Detector("noiseprint", "Composite Splicing", "Noiseprint blind heat map as is", noiseprint, ("torch",)),
        Detector("jpeg_ghost", "JPEG Ghost Maps", "distance of each block's ghost quality from the dominant one", jpeg_ghost),
        Detector("minmax", "Min/Max Deviation", "|local density of strict extrema - median|, 32x32 window", minmax),
        Detector("median_filter", "Median Filtering", "block probability, flat blocks zeroed; image score = max", median_filter, ("xgboost",)),
        Detector("copy_move", "Copy-Move Forgery", "disks at clustered keypoints; image score = clustered matches", copy_move),
        Detector("illuminant", "Illuminant Map", "cell light colour angle to its neighbours (grey pixels); image score = 99th percentile", illuminant),
        Detector("cfa", "CFA Traces", "probability a 32 x 32 block lacks the demosaicing trace (0 when the image has none); image score = robust peak", cfa_traces),
        Detector("chromatic", "Chromatic Aberration", "robust z of each 96 x 96 block's colour shift against one radial lens model (0 when the aberration is too small to measure); image score = max", chromatic),
        Detector("spectral", "Spectral Fingerprint", "64 x 64 tile excess of residual power at the image's spectral peaks (or the 8 pixel grid frequencies); image score = robust peak", spectral),
        Detector("dimples", "JPEG Dimples", "share of the camera encoder's corner dimple a 128 x 128 window lacks (1 on another grid, 0 when the image has none); image score = 99th percentile", jpeg_dimples),
        Detector("jpeg_grid", "JPEG Grid Map", "share of the image's JPEG grid (DCT zero votes) a 64 x 64 window lacks, 1 where another grid wins (0 without a grid); image score = 99th percentile", jpeg_grid),
        Detector("dense_copy_move", "Dense Copy-Move", "copy and source regions 1, self-matching regions (repeating patterns) 0.5 (Zernike disks, PatchMatch, affine field fit); image score = share of the image in separate copied pairs", dense_copy_move),
        Detector("jpeg_compat", "JPEG Compatibility", "8 x 8 blocks off the estimated earlier JPEG lattice (lossless files only, 0 without JPEG history); image score = share of incompatible blocks", jpeg_compat),
        Detector("nlf", "Noise Level Function", "|log ratio| of 3 x 3 block (96 px) noise to the image's noise curve at the same brightness, capped at 1; image score = 99th percentile", noise_level),
        Detector("blur", "Blur & Sharpness", "|log edge blur width - median of a 21 x 21 window of 32 px cells| in robust units, cells without edges filled from their neighbours; image score = 99th percentile", blur_consistency),
        Detector("sharpen", "Blur & Sharpness", "sharpening rim height above the median of a 21 x 21 cell window, in robust units; image score = 99th percentile", sharpen_consistency),
        Detector("double_quant", "Multiple Compression", "probability a block was compressed once (aligned double JPEG); image score = share of misfit a first libjpeg table explains", double_quant),
    ]
}
