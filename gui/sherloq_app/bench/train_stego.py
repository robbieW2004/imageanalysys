"""Train the Trained Steganalysis models.

  python -m gui.sherloq_app.bench.train_stego PHOTOS [--out gui/models]

PHOTOS is a folder of camera photos (JPEG, PNG or TIFF, colour). Every photo
is used at its own size and reduced to 1024 pixels on the short side. Up to
64 tiles of 256 pixels per image get the colour residual features of
``core.stego_ml``, clean and after simulated embedding at 0.1, 0.2 and 0.4
bits per colour value:

* LSB matching: every value changes by plus or minus one with probability
  rate / 2 (what Sherloq's password scattering hider does with matching on).
* HILL: ternary changes with the probabilities that minimise the HILL
  distortion at the payload (the optimal embedding simulator; Sherloq's
  Adaptive Hiding codes the same costs with syndrome trellis codes).

Three folds by photo give out of fold scores of every clean image; the
threshold on the mean tile vote is set at 5% false alarms on them and the
detection rates at each payload are stored in the model. The final model is
fitted on all photos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import stego_ml
from gui.sherloq_app.core.hide_adaptive import hill_costs

RATES = (0.1, 0.2, 0.4)
METHODS = {"lsbm": "LSB matching", "hill": "Adaptive (HILL)"}
TRAIN_TILES = 12
FALSE_ALARM = 0.05
TILE_COUNTS = (1, 2, 4, 8, 16, 32, 64)  # thresholds for the mean vote of this many tiles
EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def lsb_matching(image: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    x = image.astype(np.int16)
    change = rng.random(x.shape) < rate / 2
    step = rng.choice(np.array([-1, 1], np.int16), x.shape)
    step[x == 0] = 1
    step[x == 255] = -1
    return np.clip(x + change * step, 0, 255).astype(np.uint8)


def _ternary_entropy(p: np.ndarray) -> np.ndarray:
    q = 1 - 2 * p
    return -2 * p * np.log2(np.maximum(p, 1e-300)) - q * np.log2(np.maximum(q, 1e-300))


def hill_simulator(image: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    rho = np.dstack([hill_costs(image[:, :, k]) for k in range(3)])
    target = rate * rho.size
    lo, hi = 1e-6, 1e6
    for _ in range(60):
        lam = np.sqrt(lo * hi)
        e = np.exp(-lam * rho)
        p = e / (1 + 2 * e)
        if _ternary_entropy(p).sum() > target:
            lo = lam
        else:
            hi = lam
    r = rng.random(rho.shape)
    x = image.astype(np.int16) + (r < p) - ((r >= p) & (r < 2 * p))
    return np.clip(x, 0, 255).astype(np.uint8)


SIMULATORS = {"lsbm": lsb_matching, "hill": hill_simulator}


def image_versions(path: str):
    img = cv.imread(path, cv.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < stego_ml.TILE:
        return []
    h, w = img.shape[:2]
    s = 1024 / min(h, w)
    out = [("native", img)]
    if s < 1:
        out.append(("1024", cv.resize(img, (round(w * s), round(h * s)), interpolation=cv.INTER_AREA)))
    return out


def image_rows(args) -> list[dict]:
    """Features of every grid tile of every version of one photo, clean and
    at every method and rate."""
    index, path = args
    rng = np.random.default_rng(index)
    rows = []
    for version, img in image_versions(path):
        grid = stego_ml.tile_grid(img.shape)
        tiles = [np.ascontiguousarray(img[y : y + s, x : x + s]) for y, x, s in grid]
        row = {"photo": index, "path": path, "version": version,
               "clean": np.array([stego_ml.color_features(t) for t in tiles], np.float32)}
        for m, sim in SIMULATORS.items():
            for rate in RATES:
                row[(m, rate)] = np.array([stego_ml.color_features(sim(t, rate, rng)) for t in tiles], np.float32)
        rows.append(row)
    return rows


def build_dataset(paths: list[str], workers: int = 4) -> list[dict]:
    with ProcessPoolExecutor(workers) as ex:
        return [r for rows in ex.map(image_rows, enumerate(paths)) for r in rows]


def training_pairs(rows: list[dict], method: str, rng: np.random.Generator):
    """Up to TRAIN_TILES tiles per image: clean and stego at a random rate."""
    cover, stego = [], []
    for r in rows:
        n = len(r["clean"])
        pick = rng.choice(n, min(n, TRAIN_TILES), replace=False)
        for i in pick:
            cover.append(r["clean"][i])
            stego.append(r[(method, RATES[rng.integers(len(RATES))])][i])
    return np.array(cover), np.array(stego)


def fit(rows: list[dict], method: str, seed: int = 0) -> stego_ml.Ensemble:
    rng = np.random.default_rng(seed)
    cover, stego = training_pairs(rows, method, rng)
    return stego_ml.Ensemble.fit(cover, stego, learners=101, d_sub=150, rng=rng)


def cross_validate(rows: list[dict], method: str, folds: int = 3) -> dict:
    """Out of fold mean tile votes of clean and stego images."""
    clean, stego, tiles = [], {rate: [] for rate in RATES}, []
    versions, per_image = [], []
    for f in range(folds):
        train = [r for r in rows if r["photo"] % folds != f]
        test = [r for r in rows if r["photo"] % folds == f]
        model = fit(train, method, seed=f)
        for r in test:
            v = model.votes(r["clean"])
            clean.append(float(v.mean()))
            tiles.extend(v.tolist())
            per_image.append(v)
            versions.append(r["version"])
            for rate in RATES:
                stego[rate].append(float(model.votes(r[(method, rate)]).mean()))
    return {"clean": np.array(clean), "stego": {k: np.array(v) for k, v in stego.items()},
            "tiles": np.array(tiles), "versions": np.array(versions), "per_image": per_image}


def thresholds_by_count(per_image: list[np.ndarray], seed: int = 0, draws: int = 20) -> dict[str, float]:
    """Threshold for the mean vote of n tiles of one clean image, for every
    n in TILE_COUNTS: random n tile subsets of each out of fold image keep
    the correlation of tiles within a picture."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in TILE_COUNTS:
        means = [float(rng.choice(v, min(n, len(v)), replace=False).mean()) for v in per_image for _ in range(draws)]
        out[str(n)] = float(np.quantile(means, 1 - FALSE_ALARM))
    return out


def summary(cv_result: dict) -> dict:
    clean = cv_result["clean"]
    by_count = thresholds_by_count(cv_result["per_image"])
    meta = {"thresholds": by_count}
    limits = np.array([stego_ml.threshold_for(meta, len(v)) for v in cv_result["per_image"]])
    thr = float(np.quantile(clean, 1 - FALSE_ALARM))
    out = {"threshold": thr, "thresholds": by_count, "tile_threshold": float(np.quantile(cv_result["tiles"], 1 - FALSE_ALARM)),
           "false_alarm": float((clean > limits).mean()), "clean_images": len(clean), "detection": {}}
    for rate, s in cv_result["stego"].items():
        per = {"all": float((s > limits).mean())}
        for version in sorted(set(cv_result["versions"])):
            sel = cv_result["versions"] == version
            per[version] = float((s[sel] > limits[sel]).mean())
        out["detection"][str(rate)] = per
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m gui.sherloq_app.bench.train_stego", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photos")
    p.add_argument("--out", default=str(stego_ml.MODEL_DIR))
    p.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    a = p.parse_args(argv)
    paths = sorted(str(f) for f in Path(a.photos).iterdir() if f.suffix.lower() in EXT)
    if not paths:
        sys.exit("no photos found")
    print(f"{len(paths)} photos: extracting features", flush=True)
    rows = build_dataset(paths, a.workers)
    for method, name in METHODS.items():
        result = summary(cross_validate(rows, method))
        model = fit(rows, method)
        model.meta = {"name": name, "features": "colour residual co-occurrence (7 SRM kernels, T=2)", "tile": stego_ml.TILE,
                      "rates": list(RATES), "photos": len(paths), "images": len(rows), **result}
        out = Path(a.out) / stego_ml.MODELS[name]
        model.save(out)
        print(name, json.dumps(result, indent=1), "->", out, flush=True)


if __name__ == "__main__":
    main()
