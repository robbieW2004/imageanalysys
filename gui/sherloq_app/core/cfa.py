"""Colour filter array (demosaicing) traces.

Almost every camera sensor sees one colour per pixel through a Bayer filter:
green on one quincunx lattice (half the pixels), red and blue on the rest.
Demosaicing fills in the missing green values from their neighbours, so on
the *interpolated* green lattice a linear predictor from the four neighbours
fits much better than on the *acquired* one. A region that was pasted from
another image, resampled, blurred or synthesized loses this pattern (or has
it on the other lattice, when pasted at an odd offset).

Following A. Ferrara, T. Bianchi, A. De Rosa and A. Piva, "Image forgery
localization via fine-grained analysis of CFA artifacts", IEEE Trans.
Information Forensics and Security 7(5), 2012: per block, the log ratio of
the prediction error energy on the acquired and the interpolated lattice; a
two component Gaussian mixture (authentic around its mean, no trace around 0)
turns it into a probability that the block lacks demosaicing traces.

JPEG compression below about quality 90, downscaling and heavy denoising
erase the traces: :attr:`CfaMap.present` says whether the image as a whole
still has them, and the map means nothing when it does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

# bilinear prediction of a green value from its four green neighbours
PREDICTOR = np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], np.float32)
EPS = 0.05  # error energy floor (grey levels squared) against log(0) on clean interpolation
FLAT = 0.5  # blocks with less mean error energy than this carry no information
PRESENT = 0.4  # median log ratio above which the image has demosaicing traces


@dataclass
class CfaMap:
    block: int
    phase: int  # lattice of the interpolated green values: 0 = (x + y) even, 1 = odd
    strength: float  # median per block log ratio (acquired / interpolated error energy)
    feature: np.ndarray  # per block log ratio on the image's lattice; NaN where flat
    prob: np.ndarray  # per block probability of no demosaicing trace; NaN where flat
    flipped: np.ndarray  # per block: the trace is clear but on the other lattice

    @property
    def present(self) -> bool:
        return self.strength >= PRESENT

    def summary(self) -> str:
        good = np.isfinite(self.feature)
        if not good.any():
            return "No textured blocks: nothing to measure."
        if not self.present:
            return (
                f"<b>No demosaicing traces</b> (median log ratio {self.strength:.2f}, below {PRESENT}): the image "
                "was compressed below about quality 90, resized, denoised, not taken through a Bayer filter or "
                "synthesized. The map is not meaningful."
            )
        lattice = "even" if self.phase == 0 else "odd"
        share = float(np.nanmean(self.prob[good] > 0.5)) * 100
        flips = int(self.flipped.sum())
        return (
            f"<b>Demosaicing traces present</b> (median log ratio {self.strength:.2f}; interpolated green on the "
            f"{lattice} (x + y) lattice). {share:.1f}% of textured blocks look untouched by a demosaicing "
            f"pattern; {flips} block(s) carry it on the other lattice (pasted at an odd offset)."
        )


def green_error(image: np.ndarray) -> np.ndarray:
    """Green minus its bilinear prediction from the four green neighbours."""
    g = (image[:, :, 1] if image.ndim == 3 else image).astype(np.float32)
    return g - cv.filter2D(g, -1, PREDICTOR, borderType=cv.BORDER_REFLECT_101)


def lattice_energy(image: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean squared prediction error per block on the even and odd lattices,
    each of shape (rows, cols); blocks start at even coordinates."""
    block = max(2, block - block % 2)
    e = green_error(image)
    e2 = e * e
    rows, cols = e2.shape[0] // block, e2.shape[1] // block
    e2 = e2[: rows * block, : cols * block]
    parity = (np.add.outer(np.arange(rows * block), np.arange(cols * block)) & 1).astype(bool)
    half = block * block / 2

    def per_block(x):
        return x.reshape(rows, block, cols, block).sum(axis=(1, 3)) / half

    odd = per_block(np.where(parity, e2, 0))
    even = per_block(e2) - odd
    return even, odd


def _loglik(v: np.ndarray, mean: float, sd: float) -> np.ndarray:
    return -0.5 * ((v - mean) / sd) ** 2 - np.log(sd)


def _share(l_a: np.ndarray, l_b: np.ndarray) -> np.ndarray:
    """Posterior of component a from two log likelihoods (no underflow)."""
    return 1 / (1 + np.exp(np.clip(l_b - l_a, -500, 500)))


def _mixture(values: np.ndarray, iterations: int = 100) -> tuple[float, float, float]:
    """EM for authentic N(mu, s1) plus no trace N(0, s2); returns (mu, s1, s2)."""
    mu = float(np.median(values))
    s1 = float(1.4826 * np.median(np.abs(values - mu))) + 1e-3
    s2 = max(s1, abs(mu) / 3)  # the no trace component spans 0 to the authentic mode
    w = 0.9
    for _ in range(iterations):
        r = _share(_loglik(values, mu, s1) + np.log(w), _loglik(values, 0.0, s2) + np.log(1 - w))
        n1 = float(r.sum())
        if n1 < 1 or n1 > len(values) - 1:
            break
        mu = float((r * values).sum() / n1)
        s1 = float(np.sqrt((r * (values - mu) ** 2).sum() / n1)) + 1e-3
        s2 = float(np.sqrt(((1 - r) * values**2).sum() / (len(values) - n1))) + 1e-3
        w = min(max(n1 / len(values), 1e-3), 1 - 1e-3)
    return mu, s1, s2


def analyse(image: np.ndarray, block: int = 16) -> CfaMap:
    """Per block demosaicing trace of a colour image (BGR, 8 bit)."""
    block = max(2, block - block % 2)
    even, odd = lattice_energy(image, block)
    flat = (even + odd) / 2 < FLAT
    ratio = np.log((odd + EPS) / (even + EPS))  # > 0: even lattice interpolated
    ratio[flat] = np.nan
    good = np.isfinite(ratio)
    if not good.any():
        empty = np.full(ratio.shape, np.nan)
        return CfaMap(block, 0, 0.0, empty, empty.copy(), np.zeros(ratio.shape, bool))
    med = float(np.median(ratio[good]))
    phase = 0 if med >= 0 else 1
    feature = ratio if phase == 0 else -ratio
    strength = abs(med)
    mu, s1, s2 = _mixture(feature[good])
    # equal priors, as Ferrara et al.: the likelihood ratio decides
    with np.errstate(invalid="ignore"):
        prob = _share(_loglik(feature, 0.0, s2), _loglik(feature, mu, s1))
    prob[~good] = np.nan
    # a clear trace (as strong as the image's own) on the other lattice
    flipped = good & (feature < -max(strength / 2, PRESENT))
    prob[flipped] = 1.0
    return CfaMap(block, phase, strength, feature, prob, flipped)


def score_map(image: np.ndarray, block: int = 16) -> np.ndarray:
    """Per pixel probability of no demosaicing trace (0 where the image has
    none at all or the block is flat), for the benchmark and Region Test."""
    m = analyse(image, block)
    out = np.zeros(image.shape[:2], np.float32)
    if not m.present:
        return out
    p = np.where(np.isfinite(m.prob), m.prob, 0).astype(np.float32)
    big = np.kron(p, np.ones((m.block, m.block), np.float32))
    out[: big.shape[0], : big.shape[1]] = big
    return out
