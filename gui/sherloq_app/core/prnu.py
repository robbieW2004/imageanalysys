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
5. Localization computes the same correlation in a sliding window; areas
   where the camera pattern is missing are candidates for tampering.

This module has no Qt dependency so it can be unit tested on its own.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pywt

from gui.sherloq_app.core import dwt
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
    coeffs = dwt.wavedec2(img, _WAVELET, mode="periodization", level=level)
    out = [np.zeros_like(coeffs[0])]
    for detail in coeffs[1:]:
        out.append(tuple(_wiener_coeffs(d, sigma0) for d in detail))
    residual = dwt.waverec2(out, _WAVELET, mode="periodization")[:h, :w]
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


def _orientations(shape: tuple[int, int], fingerprint: np.ndarray) -> list[np.ndarray]:
    """Fingerprint orientations that fit an image of ``shape``."""
    if fingerprint.shape == tuple(shape):
        return [fingerprint, np.rot90(fingerprint, 2)]
    if fingerprint.shape == tuple(shape)[::-1]:
        return [np.rot90(fingerprint, 1), np.rot90(fingerprint, 3)]
    return []


def _best(gray: np.ndarray, residual: np.ndarray, fingerprint: np.ndarray):
    """(pce, oriented fingerprint) for the best orientation, or None."""
    scored = [(pce(residual, gray * k), k) for k in _orientations(gray.shape, fingerprint)]
    return max(scored, key=lambda t: t[0]) if scored else None


def match(gray: np.ndarray, fingerprint: np.ndarray) -> float | None:
    """PCE between a query image and a fingerprint.

    Tries the fingerprint as stored, rotated 180 degrees and, for
    portrait/landscape swaps, rotated 90 degrees both ways. Returns None if
    the sizes are incompatible.
    """
    gray = np.asarray(gray, np.float32)
    if not _orientations(gray.shape, fingerprint):
        return None
    best = _best(gray, noise_residual(gray), fingerprint)
    return best[0]


def localization_map(
    gray: np.ndarray, fingerprint: np.ndarray, window: int | None = None
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Local correlation between the image residual and the expected PRNU.

    For every pixel, the normalized correlation between the noise residual W
    and I * K is computed over a ``window`` x ``window`` neighbourhood (Chen
    et al. 2008 use 128x128). By default the window is 128, reduced for
    images smaller than 1024 pixels on the short side (minimum 32). Regions where the camera pattern is missing,
    for example pasted from another source or heavily retouched, show low
    correlation.

    Returns ``(rho, reliable, pce)``:

    * ``rho``: float32 map, same shape as ``gray``.
    * ``reliable``: bool map, False where at least half the window is very
      dark or saturated (PRNU is weak or absent there, so low values mean
      nothing).
    * ``pce``: global PCE for the orientation used.

    Returns None if the sizes are incompatible. Textured regions also lower
    the correlation, so low values are evidence to inspect, not proof.
    """
    gray = np.asarray(gray, np.float32)
    if not _orientations(gray.shape, fingerprint):
        return None
    if window is None:
        # 128 for normal photos, smaller for small images so the map stays sharp
        window = int(np.clip(min(gray.shape) // 8, 32, 128))
    w = noise_residual(gray).astype(np.float64)
    score, k = _best(gray, w, fingerprint)
    y = gray.astype(np.float64) * k
    y -= y.mean()

    def box(a):
        return uniform_filter(a, size=window, mode="reflect")

    mw, my = box(w), box(y)
    cov = box(w * y) - mw * my
    vw = np.maximum(box(w * w) - mw * mw, 0.0)
    vy = np.maximum(box(y * y) - my * my, 0.0)
    rho = cov / np.sqrt(vw * vy + 1e-12)
    clipped = ((gray <= 15) | (gray >= _SATURATION)).astype(np.float64)
    reliable = box(clipped) < 0.5
    return rho.astype(np.float32), reliable, float(score)


def tamper_score(rho: np.ndarray, reliable: np.ndarray) -> np.ndarray:
    """Map local correlation to 0..1, where 1 means the camera pattern is absent.

    Values are relative to the median correlation of reliable areas, which is
    taken as what an untouched region of this image looks like.
    """
    ref = np.median(rho[reliable]) if reliable.any() else np.median(rho)
    if ref <= 0:
        return np.ones_like(rho)
    return np.clip(1.0 - rho / ref, 0.0, 1.0).astype(np.float32)
