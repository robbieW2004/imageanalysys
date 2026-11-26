"""Sensor pattern noise (PRNU) estimation and matching.

Implements the standard pipeline described in:

* J. Lukas, J. Fridrich, M. Goljan, "Digital camera identification from sensor
  pattern noise", IEEE Trans. Information Forensics and Security, 1(2), 2006.
* M. Chen, J. Fridrich, M. Goljan, J. Lukas, "Determining image origin and
  integrity using sensor noise", IEEE Trans. Information Forensics and
  Security, 3(1), 2008.
* M. Goljan, J. Fridrich, T. Filler, "Large scale test of sensor fingerprint
  camera identification", Proc. SPIE 7254, 2009.

Pipeline:
1. Noise residual W = I - F(I), with F a wavelet domain local Wiener denoiser.
2. Fingerprint K = sum(W_i * I_i) / sum(I_i^2) (maximum likelihood estimate).
3. K is cleaned with row/column zero mean and Wiener filtering in the DFT
   domain to suppress artifacts shared by different cameras (JPEG grid, CFA).
4. Detection uses Peak to Correlation Energy (PCE) between the residual of
   the query image and I * K. PCE above ~60 is the customary decision
   threshold.

This module has no Qt dependency so it can be unit tested on its own.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pywt
from scipy.ndimage import uniform_filter

METHOD_ID = "lukas-pce-v1"
PCE_THRESHOLD = 60.0
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

_WAVELET = "db8"
_LEVELS = 4
_SIGMA0 = 3.0  # assumed noise std on the 0..255 scale
_WINDOWS = (3, 5, 7, 9)
_SATURATION = 250.0
_PEAK_EXCLUSION = 11  # neighbourhood excluded from correlation energy


# Dataset handling ---------------------------------------------------------


def parse_camera_label(filename: str) -> str:
    """Camera label from a file name such as ``Canon_EOS_1234.jpg``.

    Everything before the last underscore is the label. Names with fewer than
    two underscores use the whole stem, which matches the original behaviour.
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    return "_".join(parts[:-1]) if len(parts) >= 3 else stem


def scan_dataset(path: str) -> dict[str, list[str]]:
    """Group images by camera label. Cameras with fewer than 2 images are dropped."""
    camera_imgs: dict[str, list[str]] = defaultdict(list)
    for dirpath, _, files in os.walk(path):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
                camera_imgs[parse_camera_label(f)].append(os.path.join(dirpath, f))
    return {k: sorted(v) for k, v in camera_imgs.items() if len(v) >= 2}


def folder_hash(paths: list[str]) -> str:
    """Cheap change detector: path, size and modification time of every file."""
    h = hashlib.sha256(METHOD_ID.encode())
    for p in sorted(paths):
        st = os.stat(p)
        h.update(f"{os.path.abspath(p)}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR or gray uint8 image to float32 luminance on the 0..255 scale."""
    if image.ndim == 3:
        b, g, r = image[..., 0], image[..., 1], image[..., 2]
        gray = 0.299 * r.astype(np.float32) + 0.587 * g + 0.114 * b
    else:
        gray = image
    return np.asarray(gray, dtype=np.float32)


# Residual extraction ------------------------------------------------------


def _wiener_coeffs(c: np.ndarray, sigma0: float) -> np.ndarray:
    """Noise part of a wavelet detail subband (Lukas et al. 2006, appendix A)."""
    c2 = c * c
    s0 = sigma0 * sigma0
    var = None
    for w in _WINDOWS:
        local = np.maximum(uniform_filter(c2, size=w, mode="reflect") - s0, 0.0)
        var = local if var is None else np.minimum(var, local)
    return c * s0 / (var + s0)


def noise_residual(gray: np.ndarray, sigma0: float = _SIGMA0) -> np.ndarray:
    """PRNU noise residual of a gray image (0..255), same shape as input."""
    img = np.asarray(gray, dtype=np.float64)
    h, w = img.shape
    # periodization needs dimensions divisible by 2**levels
    m = 2**_LEVELS
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw)), mode="symmetric")
    level = max(1, min(_LEVELS, pywt.dwtn_max_level(img.shape, _WAVELET)))
    coeffs = pywt.wavedec2(img, _WAVELET, mode="periodization", level=level)
    out = [np.zeros_like(coeffs[0])]
    for detail in coeffs[1:]:
        out.append(tuple(_wiener_coeffs(d, sigma0) for d in detail))
    residual = pywt.waverec2(out, _WAVELET, mode="periodization")[:h, :w]
    return zero_mean(residual).astype(np.float32)


def zero_mean(x: np.ndarray) -> np.ndarray:
    """Remove row and column means (suppresses linear CFA/readout artifacts)."""
    x = x - x.mean()
    x = x - x.mean(axis=1, keepdims=True)
    x = x - x.mean(axis=0, keepdims=True)
    return x


def wiener_dft(k: np.ndarray) -> np.ndarray:
    """Suppress periodic peaks in the fingerprint spectrum (Chen et al. 2008)."""
    k = np.asarray(k, dtype=np.float64)
    sigma = k.std()
    if sigma == 0:
        return k.astype(np.float32)
    f = np.fft.fft2(k) / np.sqrt(k.size)
    mag = np.abs(f)
    var = sigma * sigma
    local = np.maximum(uniform_filter(mag * mag, size=3, mode="wrap") - var, 0.0)
    noise_mag = mag * var / (local + var)
    safe = np.where(mag == 0, 1.0, mag)
    f = f * np.where(mag == 0, 0.0, noise_mag / safe)
    return np.real(np.fft.ifft2(f * np.sqrt(k.size))).astype(np.float32)


# Fingerprint estimation ---------------------------------------------------


class FingerprintAccumulator:
    """Streaming maximum likelihood estimate of a camera fingerprint.

    All images must share one shape. Images with a different shape are
    rejected by :meth:`add` (returns False) because PRNU requires pixel
    alignment; cropping or resizing would destroy it.
    """

    def __init__(self) -> None:
        self.num: np.ndarray | None = None
        self.den: np.ndarray | None = None
        self.count = 0

    @property
    def shape(self) -> tuple[int, int] | None:
        return None if self.num is None else self.num.shape

    def add(self, gray: np.ndarray) -> bool:
        gray = np.asarray(gray, dtype=np.float32)
        if self.num is not None and gray.shape != self.num.shape:
            return False
        w = noise_residual(gray)
        intensity = np.where(gray >= _SATURATION, 0.0, gray).astype(np.float32)
        if self.num is None:
            self.num = np.zeros(gray.shape, np.float64)
            self.den = np.zeros(gray.shape, np.float64)
        self.num += w * intensity
        self.den += intensity * intensity
        self.count += 1
        return True

    def result(self) -> np.ndarray | None:
        if self.num is None:
            return None
        k = self.num / (self.den + 1.0)
        return wiener_dft(zero_mean(k))


def dominant_shape(shapes: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Most common image shape, used as the reference for one camera."""
    return Counter(shapes).most_common(1)[0][0] if shapes else None


# Detection ----------------------------------------------------------------


def pce(x: np.ndarray, y: np.ndarray) -> float:
    """Peak to Correlation Energy at zero shift between two equal size arrays.

    The sign of the peak is kept, so anticorrelated inputs give negative values.
    """
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    x = x - x.mean()
    y = y - y.mean()
    xc = np.real(np.fft.ifft2(np.fft.fft2(x) * np.conj(np.fft.fft2(y))))
    peak = xc[0, 0]
    # exclude a neighbourhood around the peak (with wraparound)
    r = _PEAK_EXCLUSION // 2
    mask = np.ones(xc.shape, bool)
    rows = np.arange(-r, r + 1) % xc.shape[0]
    cols = np.arange(-r, r + 1) % xc.shape[1]
    mask[np.ix_(rows, cols)] = False
    energy = np.mean(xc[mask] ** 2)
    if energy <= 0:
        return 0.0
    return float(np.sign(peak) * peak * peak / energy)


def match(gray: np.ndarray, fingerprint: np.ndarray) -> float | None:
    """PCE between a query image and a fingerprint.

    Tries the fingerprint as stored and, for portrait/landscape swaps, rotated
    by 90 degrees both ways. Returns None if the sizes are incompatible.
    """
    gray = np.asarray(gray, np.float32)
    candidates = []
    if fingerprint.shape == gray.shape:
        candidates = [fingerprint, np.rot90(fingerprint, 2)]
    elif fingerprint.shape == gray.shape[::-1]:
        candidates = [np.rot90(fingerprint, 1), np.rot90(fingerprint, 3)]
    if not candidates:
        return None
    w = noise_residual(gray)
    return max(pce(w, gray * k) for k in candidates)
