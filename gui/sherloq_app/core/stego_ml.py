"""Trained steganalysis: rich statistics of the noise and an ensemble of
linear classifiers.

The hand made attacks (LSB, JPEG, palette steganalysis) each test one
weakness of one embedding scheme. Methods that change pixels by plus or
minus one where the picture is busiest (LSB matching, content adaptive
coding) leave no such weakness; they only shift the joint statistics of
neighbouring noise values a little. Machine learned steganalysis measures
thousands of those statistics and learns from examples how embedding moves
them.

* Spatial features: SPAM (T. Pevny, P. Bas, J. Fridrich, "Steganalysis by
  subtractive pixel adjacency matrix", IEEE TIFS 5(2), 2010): second order
  Markov transition probabilities of neighbouring pixel differences,
  truncated at 3, averaged over the four straight and the four diagonal
  directions (686 values), per colour channel and averaged.
* Classifier: the ensemble of Fisher linear discriminants of J. Kodovsky,
  J. Fridrich and V. Holub ("Ensemble classifiers for steganalysis of
  digital media", IEEE TIFS 7(2), 2012): many discriminants, each on a
  random subset of the features and a bootstrap sample of the training
  images, vote.

Models are trained by ``gui/sherloq_app/bench/train_stego.py`` on images
made by Sherloq's own hiders and stored as small npz files in gui/models.

No Qt dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SPAM_T = 3
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


# ---------------------------------------------------------------- features
def _markov(d: np.ndarray, axis_shift, T: int = SPAM_T) -> np.ndarray:
    """Second order transition probabilities of the difference array ``d``
    along the step ``axis_shift`` = (dy, dx): P(d2 | d0, d1) over triples."""
    dy, dx = axis_shift
    h, w = d.shape
    a = d[: h - 2 * dy, : w - 2 * dx]
    b = d[dy : h - dy, dx : w - dx]
    c = d[2 * dy :, 2 * dx :]
    n = 2 * T + 1
    idx = ((a + T) * n + (b + T)) * n + (c + T)
    counts = np.bincount(idx.ravel(), minlength=n**3).reshape(n * n, n).astype(np.float64)
    s = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, s, out=np.zeros_like(counts), where=s > 0).ravel()


def spam(plane: np.ndarray, T: int = SPAM_T) -> np.ndarray:
    """686 SPAM features of one channel (first 343 straight, then diagonal)."""
    x = np.asarray(plane, np.int32)
    straight, diagonal = [], []
    for v in (x, x[:, ::-1], x.T, x.T[:, ::-1]):  # right, left, down, up
        d = np.clip(v[:, :-1] - v[:, 1:], -T, T)
        straight.append(_markov(d, (0, 1), T))
    for v in (x, x[::-1, ::-1], x[:, ::-1], x[::-1, :]):  # the four diagonal directions
        d = np.clip(v[:-1, :-1] - v[1:, 1:], -T, T)
        diagonal.append(_markov(d, (1, 1), T))
    return np.concatenate([np.mean(straight, axis=0), np.mean(diagonal, axis=0)])


def spatial_features(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        return spam(img)
    return np.mean([spam(img[:, :, k]) for k in range(min(3, img.shape[2]))], axis=0)


# -------------------------------------------------------------- classifier
@dataclass
class Ensemble:
    """Kodovsky's FLD ensemble: base learner k projects the features
    ``subsets[k]`` on ``weights[k]`` and votes stego above ``thresholds[k]``."""

    subsets: np.ndarray  # (L, d_sub) feature indices
    weights: np.ndarray  # (L, d_sub)
    thresholds: np.ndarray  # (L,)
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(
        cls, cover: np.ndarray, stego: np.ndarray, learners: int = 101, d_sub: int | None = None,
        rng: np.random.Generator | None = None, meta: dict | None = None,
    ) -> Ensemble:
        """``cover`` and ``stego``: (n, d) feature rows; row i of both comes
        from the same cover image, and bootstrap samples keep the pairs."""
        rng = rng or np.random.default_rng(0)
        cover, stego = np.asarray(cover, np.float64), np.asarray(stego, np.float64)
        n, d = cover.shape
        d_sub = d_sub or min(d, max(10, n // 2))
        subsets = np.zeros((learners, d_sub), np.int32)
        weights = np.zeros((learners, d_sub))
        thresholds = np.zeros(learners)
        for k in range(learners):
            sub = np.sort(rng.choice(d, d_sub, replace=False))
            boot = rng.integers(0, n, n)
            c, s = cover[boot][:, sub], stego[boot][:, sub]
            w, t = _fld(c, s)
            subsets[k], weights[k], thresholds[k] = sub, w, t
        return cls(subsets, weights, thresholds, dict(meta or {}))

    def votes(self, features: np.ndarray) -> np.ndarray:
        """Share of the base learners that call each row stego (0 to 1)."""
        x = np.atleast_2d(np.asarray(features, np.float64))
        proj = np.einsum("nld,ld->nl", x[:, self.subsets], self.weights)
        return (proj > self.thresholds[None]).mean(axis=1)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, subsets=self.subsets.astype(np.int16), weights=self.weights.astype(np.float32),
            thresholds=self.thresholds, meta=np.array(json.dumps(self.meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> Ensemble:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                z["subsets"].astype(np.int64), z["weights"].astype(np.float64), z["thresholds"],
                json.loads(str(z["meta"])),
            )


def _fld(cover: np.ndarray, stego: np.ndarray) -> tuple[np.ndarray, float]:
    """Fisher linear discriminant with a small ridge, and the threshold with
    the fewest training errors."""
    mu0, mu1 = cover.mean(0), stego.mean(0)
    sw = np.cov(cover, rowvar=False) + np.cov(stego, rowvar=False)
    sw = np.atleast_2d(sw)
    ridge = 1e-6 * max(np.trace(sw) / len(sw), 1e-12)
    for _ in range(6):
        try:
            w = np.linalg.solve(sw + ridge * np.eye(len(sw)), mu1 - mu0)
            break
        except np.linalg.LinAlgError:
            ridge *= 100
    else:
        w = mu1 - mu0
    p0, p1 = cover @ w, stego @ w
    allp = np.sort(np.concatenate([p0, p1]))
    cand = (allp[:-1] + allp[1:]) / 2 if len(allp) > 1 else allp
    # errors for each candidate threshold: covers above it plus stegos at or below it
    s0, s1 = np.sort(p0), np.sort(p1)
    err = (len(s0) - np.searchsorted(s0, cand, "right")) + np.searchsorted(s1, cand, "right")
    return w, float(cand[int(np.argmin(err))])
