"""Trained steganalysis: rich statistics of the noise and an ensemble of
linear classifiers.

The hand made attacks (LSB, JPEG, palette steganalysis) each test one
weakness of one embedding scheme. Methods that change pixels by plus or
minus one where the picture is busiest (LSB matching, content adaptive
coding) leave no such weakness; they only shift the joint statistics of
neighbouring noise values a little. Machine learned steganalysis measures
thousands of those statistics and learns from examples how embedding moves
them.

* Colour residual features (what the shipped models use): seven high pass
  residuals of the SRM family (J. Fridrich and J. Kodovsky, "Rich models
  for steganalysis of digital images", IEEE TIFS 7(3), 2012): first,
  second and third order differences, the 3x3 and 5x5 "KB" and "KV"
  kernels, each rounded and truncated at 2, and the joint histogram of the
  red, green and blue residual at the same pixel (125 values per kernel,
  875 in all). Camera colour is interpolated from a mosaic, so the three
  residuals of a pixel are strongly tied; embedding changes each colour
  value independently and loosens that tie, which the joint histogram sees
  far better than single channel statistics (the idea behind the colour
  rich models of M. Goljan, J. Fridrich and R. Cogranne, "Rich model for
  steganalysis of color images", IEEE WIFS 2014).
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

Models are trained by ``python -m gui.sherloq_app.bench.train_stego`` on
camera photos with simulated LSB matching and HILL adaptive embedding (the
schemes of Sherloq's own hiders) and stored as small npz files in
gui/models, with a decision threshold calibrated on held out clean photos.

No Qt dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np

SPAM_T = 3
COLOR_T = 2
TILE = 256
MAX_TILES = 64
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


def _k(rows, div=1.0):
    return np.array(rows, np.float32) / div


# SRM residual kernels (correlation form)
KERNELS = {
    "1st horizontal": _k([[0, 0, 0], [0, -1, 1], [0, 0, 0]]),
    "1st vertical": _k([[0, 0, 0], [0, -1, 0], [0, 1, 0]]),
    "2nd horizontal": _k([[0, 0, 0], [1, -2, 1], [0, 0, 0]]),
    "2nd vertical": _k([[0, 1, 0], [0, -2, 0], [0, 1, 0]]),
    "KB 3x3": _k([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], 4),
    "3rd horizontal": _k([[0] * 5, [0] * 5, [0, 1, -3, 3, -1], [0] * 5, [0] * 5], 3),
    "KV 5x5": _k([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], 12),
}


def color_features(image: np.ndarray, T: int = COLOR_T) -> np.ndarray:
    """Joint (B, G, R) histogram of each truncated residual: 7 x 125 values."""
    x = np.asarray(image)[:, :, :3].astype(np.float32)
    n = 2 * T + 1
    out = []
    for k in KERNELS.values():
        r = [
            np.clip(np.round(cv.filter2D(x[:, :, c], -1, k, borderType=cv.BORDER_REFLECT)[2:-2, 2:-2]), -T, T).astype(np.int64) + T
            for c in range(3)
        ]
        h = np.bincount(((r[0] * n + r[1]) * n + r[2]).ravel(), minlength=n**3).astype(np.float64)
        out.append(h / max(h.sum(), 1.0))
    return np.concatenate(out)


def is_color(image: np.ndarray) -> bool:
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] < 3:
        return False
    sample = img[:: max(1, img.shape[0] // 64), :: max(1, img.shape[1] // 64), :3].astype(np.int16)
    return bool(np.any(sample[:, :, 0] != sample[:, :, 1]) or np.any(sample[:, :, 1] != sample[:, :, 2]))


def tile_grid(shape, tile: int = TILE, max_tiles: int = MAX_TILES) -> list[tuple[int, int, int]]:
    """Up to ``max_tiles`` (y, x, size) squares spread evenly over the image."""
    h, w = shape[:2]
    size = min(tile, h, w)
    ny, nx = max(1, h // size), max(1, w // size)
    while ny * nx > max_tiles:
        if ny >= nx:
            ny -= 1
        else:
            nx -= 1
    ys = np.linspace(0, h - size, ny).round().astype(int) if ny > 1 else [(h - size) // 2]
    xs = np.linspace(0, w - size, nx).round().astype(int) if nx > 1 else [(w - size) // 2]
    return [(int(y), int(x), size) for y in ys for x in xs]


def tile_features(image: np.ndarray, grid=None) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    img = np.asarray(image)
    grid = grid or tile_grid(img.shape)
    feats = np.array([color_features(img[y : y + s, x : x + s]) for y, x, s in grid], np.float32)
    return feats, grid


# -------------------------------------------------------------- classifier
@dataclass
class Ensemble:
    """Kodovsky's FLD ensemble: base learner k projects the features
    ``subsets[k]`` on ``weights[k]`` and votes stego above ``thresholds[k]``."""

    subsets: np.ndarray  # (L, d_sub) feature indices
    weights: np.ndarray  # (L, d_sub)
    thresholds: np.ndarray  # (L,)
    meta: dict = field(default_factory=dict)
    scales: np.ndarray | None = None  # (L,) spread of each learner's training projections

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
        scales = np.ones(learners)
        for k in range(learners):
            sub = np.sort(rng.choice(d, d_sub, replace=False))
            boot = rng.integers(0, n, n)
            c, s = cover[boot][:, sub], stego[boot][:, sub]
            w, t = _fld(c, s)
            subsets[k], weights[k], thresholds[k] = sub, w, t
            spread = np.std(np.concatenate([c @ w, s @ w]))
            scales[k] = spread if spread > 0 else 1.0
        return cls(subsets, weights, thresholds, dict(meta or {}), scales)

    def _projections(self, features: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, np.float64))
        return np.einsum("nld,ld->nl", x[:, self.subsets], self.weights)

    def votes(self, features: np.ndarray) -> np.ndarray:
        """Share of the base learners that call each row stego (0 to 1)."""
        return (self._projections(features) > self.thresholds[None]).mean(axis=1)

    def score(self, features: np.ndarray) -> np.ndarray:
        """Mean margin of the base learners, each in units of the spread of
        its training projections: a continuous version of the vote, above 0
        leaning stego. Decisions use thresholds calibrated on clean images."""
        scales = self.scales if self.scales is not None else np.ones(len(self.thresholds))
        return ((self._projections(features) - self.thresholds[None]) / scales[None]).mean(axis=1)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, subsets=self.subsets.astype(np.int16), weights=self.weights.astype(np.float32),
            thresholds=self.thresholds, meta=np.array(json.dumps(self.meta)),
            scales=self.scales if self.scales is not None else np.ones(len(self.thresholds)),
        )

    @classmethod
    def load(cls, path: str | Path) -> Ensemble:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                z["subsets"].astype(np.int64), z["weights"].astype(np.float64), z["thresholds"],
                json.loads(str(z["meta"])), z["scales"] if "scales" in z.files else None,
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


# ---------------------------------------------------------------- analysis
MODELS = {"LSB matching": "stego_lsbm.npz", "Adaptive (HILL)": "stego_hill.npz"}


@dataclass
class Verdict:
    name: str
    score: float  # mean vote over the tiles
    threshold: float  # for this many tiles, calibrated on clean photos
    flagged: bool
    votes: np.ndarray  # per tile
    tile_threshold: float
    meta: dict


def threshold_for(meta: dict, tiles: int) -> float:
    """Decision threshold on the mean vote of ``tiles`` tiles: fewer tiles
    vary more, so they need a higher threshold for the same false alarms.
    Interpolated in log tile count between the calibrated counts."""
    table = meta.get("thresholds")
    if not table:
        return float(meta.get("threshold", 0.5))
    counts = np.array(sorted(int(k) for k in table))
    values = np.array([table[str(c)] for c in counts])
    return float(np.interp(np.log(max(tiles, 1)), np.log(counts), values))


def load_models(directory: str | Path = MODEL_DIR) -> dict[str, Ensemble]:
    out = {}
    for name, file in MODELS.items():
        path = Path(directory) / file
        if path.exists():
            out[name] = Ensemble.load(path)
    return out


def analyse(image: np.ndarray, models: dict[str, Ensemble] | None = None, max_tiles: int = MAX_TILES):
    """Score up to ``max_tiles`` tiles of a colour image with every model.
    Returns (verdicts, grid); an empty list when the image is grey or
    smaller than 64 pixels."""
    img = np.asarray(image)
    models = load_models() if models is None else models
    if not is_color(img) or min(img.shape[:2]) < 64:
        return [], []
    feats, grid = tile_features(img[:, :, :3], tile_grid(img.shape, TILE, max_tiles))
    verdicts = []
    for name, model in models.items():
        votes = model.votes(feats)
        score = float(votes.mean())
        thr = threshold_for(model.meta, len(grid))
        verdicts.append(Verdict(name, score, thr, score > thr, votes, float(model.meta.get("tile_threshold", 0.5)), model.meta))
    return verdicts, grid
