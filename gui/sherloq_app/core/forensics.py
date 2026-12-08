"""Qt free implementations of tool algorithms.

The GUI widgets call these functions, and the benchmark harness
(``gui.sherloq_app.bench``) calls the same functions, so measured performance
is the performance of the code the user actually runs.
"""

from __future__ import annotations

from itertools import compress
from typing import Callable

import os

import cv2 as cv
import numpy as np
from gui.sherloq_app.core import dwt
from gui.sherloq_app.core.jpeg import compress_jpg

Progress = Callable[[int], None]
Cancelled = Callable[[], bool]


# Error Level Analysis -----------------------------------------------------


def ela_sqrt_difference(image: np.ndarray, compressed: np.ndarray) -> np.ndarray:
    """sqrt(|original - recompressed|) per channel, float32 in 0..1."""
    original = image.astype(np.float32) / 255
    return cv.sqrt(cv.absdiff(original, compressed.astype(np.float32) / 255))


def ela_map(image: np.ndarray, quality: int = 75) -> np.ndarray:
    """Channel averaged ELA response (the tool's non linear mode)."""
    diff = ela_sqrt_difference(image, compress_jpg(image, quality))
    return diff.mean(axis=2) if diff.ndim == 3 else diff


# Wavelet blocking noise level ---------------------------------------------


def wavelet_noise_map(gray: np.ndarray, blocksize: int = 8) -> np.ndarray:
    """Per block noise standard deviation from the diagonal wavelet subband.

    Median absolute deviation estimator (sigma = median(|cD|) / 0.6745) on
    non overlapping blocks of the first level db8 diagonal coefficients.
    Returns the block grid (half resolution divided by ``blocksize``).
    """
    cd = dwt.diagonal(np.double(gray), "db8")  # cD of pywt.dwt2, on all cores
    rows, cols = cd.shape[0] // blocksize, cd.shape[1] // blocksize
    cd = cd[: rows * blocksize, : cols * blocksize]
    blocks = np.abs(cd).reshape(rows, blocksize, cols, blocksize).transpose(0, 2, 1, 3)
    return np.median(blocks.reshape(rows, cols, -1), axis=2) / 0.6745


# JPEG ghosts --------------------------------------------------------------


def ghost_blocks(
    original: np.ndarray,
    qualities: list[int],
    shift_x: int = 0,
    shift_y: int = 0,
    block: int = 16,
) -> np.ndarray:
    """Normalized JPEG ghost difference per block and quality.

    Farid's JPEG ghost: squared difference between the image and its
    recompression at each quality, averaged over ``block`` x ``block`` areas
    and normalized per block to 0..1 across qualities. Shape
    (rows // block, cols // block, len(qualities)).
    """
    original = np.asarray(original)
    if original.ndim == 2:
        original = original[:, :, None]
    reference = np.asarray(original, np.float32)  # single copies: a 48 MP photo is 0.6 GB per float32 copy
    if shift_x or shift_y:
        reference = np.roll(reference, (shift_y, shift_x), axis=(0, 1))
    reference = np.ascontiguousarray(reference)
    ydim, xdim, zdim = reference.shape
    rows, cols = ydim // block, xdim // block
    src = np.ascontiguousarray(np.clip(reference, 0, 255).astype(np.uint8))

    weights = np.full((1, zdim), 1 / zdim, np.float32)
    band = block * max(1, 256 // block)  # rows per strip: bounded memory on large photos

    def one(quality):
        buf = cv.imencode(".jpg", src, [int(cv.IMWRITE_JPEG_QUALITY), quality])[1]
        resaved = cv.imdecode(buf, cv.IMREAD_UNCHANGED).reshape(src.shape)
        out = np.zeros((rows, cols))
        for y0 in range(0, rows * block, band):
            y1 = min(y0 + band, rows * block)
            d = cv.subtract(reference[y0:y1], resaved[y0:y1].astype(np.float32))
            sq = cv.multiply(d, d)
            diff = cv.transform(sq, weights) if zdim > 1 else sq
            diff = diff.reshape(y1 - y0, xdim)[:, : cols * block]
            out[y0 // block : y1 // block] = diff.reshape((y1 - y0) // block, block, cols, block).mean(axis=(1, 3), dtype=np.float64)
        return out

    from concurrent.futures import ThreadPoolExecutor  # OpenCV releases the GIL

    with ThreadPoolExecutor(max_workers=min(len(qualities), os.cpu_count() or 1) or 1) as pool:
        layers = list(pool.map(one, qualities))
    out = np.stack(layers, axis=2) if layers else np.zeros((rows, cols, 0))
    lo, hi = out.min(axis=2, keepdims=True), out.max(axis=2, keepdims=True)
    return (out - lo) / np.maximum(hi - lo, 1e-12)


# Min/Max deviation ---------------------------------------------------------


def minmax_extrema(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels strictly below / above all 8 neighbours (border pixels False)."""
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    src = np.ascontiguousarray(img if img.dtype in (np.uint8, np.float32, np.float64) else img.astype(np.float64))
    lo = cv.erode(src, kernel, borderType=cv.BORDER_REPLICATE)
    hi = cv.dilate(src, kernel, borderType=cv.BORDER_REPLICATE)
    low, high = src < lo, src > hi
    for m in (low, high):
        m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return low, high


# Median filtering detection ------------------------------------------------


def ssim(a, b, maximum=255):
    c1 = (0.01 * maximum) ** 2
    c2 = (0.03 * maximum) ** 2
    k = (11, 11)
    s = 1.5
    a2 = a ** 2
    b2 = b ** 2
    ab = a * b
    mu_a = cv.GaussianBlur(a, k, s)
    mu_b = cv.GaussianBlur(b, k, s)
    mu_a2 = mu_a ** 2
    mu_b2 = mu_b ** 2
    mu_ab = mu_a * mu_b
    s_a2 = cv.GaussianBlur(a2, k, s) - mu_a2
    s_b2 = cv.GaussianBlur(b2, k, s) - mu_b2
    s_ab = cv.GaussianBlur(ab, k, s) - mu_ab
    t1 = 2 * mu_ab + c1
    t2 = 2 * s_ab + c2
    t3 = t1 * t2
    t1 = mu_a2 + mu_b2 + c1
    t2 = s_a2 + s_b2 + c2
    t1 *= t2
    s_map = cv.divide(t3, t1)
    return cv.mean(s_map)[0]


def get_metrics(pristine, distorted):
    # Matrix precomputation
    x0 = pristine.astype(np.float64)
    y0 = distorted.astype(np.float64)
    x2 = np.sum(np.square(x0))
    y2 = np.sum(np.square(y0))
    xs = np.sum(x0)
    e = x0 - y0
    maximum = 255
    # Feature vector initialization
    m = np.zeros(8)
    # Mean Square Error (MSE)
    m[0] = np.mean(np.square(e))
    # Peak to Signal Noise Ratio (PSNR)
    m[1] = 20 * np.log10(maximum / np.sqrt(m[0])) if m[0] > 0 else -1
    # Normalized Cross-Correlation (NCC)
    m[2] = np.sum(x0 * y0) / x2 if x2 > 0 else -1
    # Average Difference (AD)
    m[3] = np.mean(e)
    # Structural Content (SC)
    m[4] = x2 / y2 if y2 > 0 else -1
    # Maximum Difference (MD)
    m[5] = np.max(e)
    # Normalized Absolute Error (NAE)
    m[6] = np.sum(np.abs(e)) / xs if xs > 0 else -1
    # Structural Similarity (SSIM)
    m[7] = ssim(x0, y0, maximum)
    return m


def median_features(image: np.ndarray, windows: int, levels: int) -> np.ndarray:
    metrics = 8
    f = np.zeros(windows * levels * metrics)
    index = 0
    for w in range(windows):
        k = 2 * (w + 1) + 1
        previous = image
        for _ in range(levels):
            filtered = cv.medianBlur(previous, k)
            f[index : index + metrics] = get_metrics(previous, filtered)
            index += metrics
            previous = filtered
    return f


MEDIAN_LAYOUTS = {8: (1, 1), 24: (1, 3), 96: (4, 3), 128: (4, 4)}  # columns: (windows, levels)


def median_probability(
    gray: np.ndarray,
    booster,
    block: int = 64,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per block probability of median filtering and block variance.

    ``booster`` is an xgboost Booster. Returns None if cancelled.
    """
    import xgboost as xgb

    from gui.sherloq_app.core.utility import pad_image

    columns = booster.num_features()
    if columns not in MEDIAN_LAYOUTS:
        raise ValueError(f"Unknown model format ({columns} features)")
    windows, levels = MEDIAN_LAYOUTS[columns]
    padded = pad_image(gray, block)
    rows, cols = padded.shape
    prob = np.zeros(((rows // block) + 1, (cols // block) + 1))
    var = np.zeros_like(prob)
    feats, coords = [], []
    for k, (i, j) in enumerate((i, j) for i in range(0, rows, block) for j in range(0, cols, block)):
        roi = padded[i : i + block, j : j + block]
        feats.append(median_features(roi, windows, levels))
        coords.append((i // block, j // block))
        var[i // block, j // block] = np.var(roi)
        if progress:
            progress(k)
        if cancelled and cancelled():
            return None
    pred = booster.predict(xgb.DMatrix(np.array(feats).reshape(len(feats), columns)))
    for (ib, jb), y in zip(coords, pred):
        prob[ib, jb] = y
    return prob, var


# Copy-move detection -------------------------------------------------------


def feature_detector(name: str):
    """A keypoint detector by name ("BRISK", "ORB", "AKAZE", "SIFT").

    OpenCV 5 moved BRISK, AKAZE and KAZE from the main module to
    ``cv.xfeatures2d`` (opencv-contrib); ORB and SIFT stay in the main module."""
    for owner in (cv, getattr(cv, "xfeatures2d", None)):
        factory = getattr(owner, f"{name}_create", None) if owner is not None else None
        if factory is not None:
            return factory()
    raise RuntimeError(f"OpenCV has no {name} detector; install opencv-contrib-python-headless")


def detect_keypoints(gray: np.ndarray, algorithm: int = 0, response: int = 10, mask=None):
    """Keypoints and descriptors, keeping those with normalized response >= ``response``.

    ``algorithm``: 0 BRISK, 1 ORB, 2 AKAZE. Returns (kpts, desc, total).
    """
    detector = feature_detector(["BRISK", "ORB", "AKAZE"][algorithm])
    kpts, desc = detector.detectAndCompute(gray, mask)
    total = len(kpts)
    if total == 0 or desc is None:
        return [], None, total
    responses = np.array([k.response for k in kpts])
    strongest = (cv.normalize(responses, None, 0, 100, cv.NORM_MINMAX) >= response).flatten()
    return list(compress(kpts, strongest)), desc[strongest], total


def match_keypoints(desc, matching: float) -> list:
    """All descriptor pairs within Hamming distance ``matching`` (self matches removed)."""
    if desc is None or len(desc) == 0:
        return []
    matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    found = matcher.radiusMatch(desc, desc, matching)
    if found is None:
        return []
    return [m for sub in found for m in sub if m.queryIdx != m.trainIdx]


def cluster_matches(
    kpts,
    matches,
    shape: tuple[int, int],
    distance: float = 0.15,
    cluster: int = 5,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
):
    """Group matches that move neighbouring keypoints by a similar offset.

    Returns (filtered_matches, clusters) or None if cancelled. Matches shorter
    than ``distance`` * min(shape) / 2 are discarded first.
    """
    if not matches:
        return [], []
    min_dist = distance * np.min(shape) / 2
    pts = np.array([p.pt for p in kpts])
    ds = np.linalg.norm([pts[m.queryIdx] - pts[m.trainIdx] for m in matches], axis=1)
    keep = ds > min_dist
    matches = [m for m, k in zip(matches, keep) if k]
    ds = ds[keep]
    clusters = []
    total = len(matches)
    for i in range(total):
        match0 = matches[i]
        d0 = ds[i]
        query0, train0 = match0.queryIdx, match0.trainIdx
        group = [match0]
        a0, b0 = pts[query0], pts[train0]
        for j in range(i + 1, total):
            match1 = matches[j]
            query1, train1 = match1.queryIdx, match1.trainIdx
            if query1 == train0 and train1 == query0:
                continue
            if np.abs(d0 - ds[j]) > min_dist:
                continue
            a1, b1 = pts[query1], pts[train1]
            aa = np.linalg.norm(a0 - a1)
            bb = np.linalg.norm(b0 - b1)
            ab = np.linalg.norm(a0 - b1)
            ba = np.linalg.norm(b0 - a1)
            if not (0 < aa < min_dist and 0 < bb < min_dist or 0 < ab < min_dist and 0 < ba < min_dist):
                continue
            for g in group:
                if g.queryIdx == train1 and g.trainIdx == query1:
                    break
            else:
                group.append(match1)
        if len(group) >= cluster:
            clusters.append(group)
        if progress:
            progress(i)
        if cancelled and cancelled():
            return None
    return matches, clusters
