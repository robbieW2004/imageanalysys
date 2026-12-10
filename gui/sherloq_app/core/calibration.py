"""Calibrated tool scores: p values against clean photos from the same source.

A tool's image score ("how odd does the heat map look") means little on its
own: a heavily textured photo from one phone scores higher than a flat scan
from another, forged or not. Given reference photos that are known to be
clean and come from the same source (same camera or app, similar size and
compression), the questioned score becomes a conformal p value:

    p = (1 + #{reference scores >= questioned score}) / (1 + n)

If the questioned photo is clean and exchangeable with the references, then
P(p <= alpha) <= alpha for every alpha (Vovk, Gammerman and Shafer,
Algorithmic Learning in a Random World, Springer 2005). The guarantee rests
entirely on that exchangeability, so ``comparability`` reports how the
questioned photo differs from the references in size and JPEG quality.

Tools are combined by full conformal prediction on the smallest per tool p
value: the questioned photo and the references are pooled, every member gets
its per tool p values against the rest of the pool, its statistic is the
smallest of them (ties broken by the largest robust z score over tools), and
the questioned photo's statistic is ranked in the pool.
This keeps the exact guarantee for any dependence between tools and, unlike
Bonferroni, does not need ``k / alpha`` references to ever reach ``alpha``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Iterable

import cv2 as cv
import numpy as np

CACHE_NAME = ".sherloq_calibration.json"
CACHE_VERSION = 1
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def conformal_p(score: float, reference: Iterable[float]) -> float:
    ref = np.asarray([r for r in reference if np.isfinite(r)], np.float64)
    return float((1 + np.count_nonzero(ref >= score)) / (1 + len(ref)))


def smallest_possible_p(n: int) -> float:
    return 1.0 / (n + 1)


def file_key(path: str) -> str:
    """Content hash, so renamed files keep their cached scores."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_images(folder: str) -> list[str]:
    out = []
    for name in sorted(os.listdir(folder)):
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS and not name.startswith("."):
            out.append(os.path.join(folder, name))
    return out


def describe(image: np.ndarray, path: str | None = None) -> dict:
    """Properties that must match for the references to be comparable."""
    from gui.sherloq_app.core.jpeg import estimate_qf

    info = {"height": int(image.shape[0]), "width": int(image.shape[1])}
    is_jpeg = path is not None and os.path.splitext(path)[1].lower() in {".jpg", ".jpeg"}
    info["jpeg_quality"] = int(estimate_qf(image)) if is_jpeg else None
    return info


@dataclass
class Reference:
    """Image scores of clean reference photos, per detector."""

    folder: str
    files: list[str] = field(default_factory=list)
    scores: dict[str, list[float]] = field(default_factory=dict)  # detector -> one score per file
    info: list[dict] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)  # file -> message

    @property
    def n(self) -> int:
        return len(self.files)


def _load_cache(folder: str) -> dict:
    path = os.path.join(folder, CACHE_NAME)
    try:
        with open(path) as f:
            data = json.load(f)
        if data.get("version") == CACHE_VERSION:
            return data.get("entries", {})
    except (OSError, ValueError):
        pass
    return {}


def _save_cache(folder: str, entries: dict) -> None:
    try:
        with open(os.path.join(folder, CACHE_NAME), "w") as f:
            json.dump({"version": CACHE_VERSION, "entries": entries}, f)
    except OSError:
        pass  # read only folder: work without a cache


def score_references(
    folder: str,
    detectors: list[str],
    progress: Callable[[int, int, str], None] | None = None,
    use_cache: bool = True,
) -> Reference:
    """Run every detector on every image in ``folder`` (cached per file content)."""
    from gui.sherloq_app.bench.detectors import DETECTORS

    files = list_images(folder)
    cache = _load_cache(folder) if use_cache else {}
    ref = Reference(folder, scores={d: [] for d in detectors})
    total = len(files)
    for i, path in enumerate(files):
        if progress:
            progress(i, total, os.path.basename(path))
        key = file_key(path)
        entry = cache.get(key, {})
        img = None
        if "info" not in entry or any(d not in entry.get("scores", {}) for d in detectors):
            img = cv.imread(path, cv.IMREAD_COLOR)
            if img is None:
                ref.errors[path] = "unreadable image"
                continue
            entry.setdefault("info", describe(img, path))
            entry.setdefault("scores", {})
            for d in detectors:
                if d not in entry["scores"]:
                    try:
                        entry["scores"][d] = float(DETECTORS[d].run(img)[1])
                    except Exception as e:  # noqa: BLE001
                        entry["scores"][d] = float("nan")
                        ref.errors[path] = f"{d}: {e}"
            cache[key] = entry
        ref.files.append(path)
        ref.info.append(entry["info"])
        for d in detectors:
            ref.scores[d].append(entry["scores"][d])
    if use_cache:
        _save_cache(folder, cache)
    if progress:
        progress(total, total, "")
    return ref


@dataclass
class Calibrated:
    detector: str
    score: float
    p_value: float
    n_reference: int
    reference_median: float


def calibrate(image: np.ndarray, reference: Reference, detectors: list[str] | None = None) -> list[Calibrated]:
    from gui.sherloq_app.bench.detectors import DETECTORS

    from gui.sherloq_app import optional

    if not detectors:  # every calibrated detector whose optional modules are installed
        detectors = [d for d in reference.scores if d in DETECTORS and not optional.missing(DETECTORS[d].needs)]
    out = []
    for d in detectors:
        ref = np.asarray(reference.scores[d], np.float64)
        ref = ref[np.isfinite(ref)]
        score = float(DETECTORS[d].run(image)[1])
        out.append(Calibrated(d, score, conformal_p(score, ref), len(ref), float(np.median(ref)) if len(ref) else float("nan")))
    return out


def combined_p(query: dict[str, float], reference: Reference, detectors: list[str] | None = None) -> float:
    """Full conformal p value of the smallest per tool p value (see module doc)."""
    names = detectors or [d for d in query if d in reference.scores]
    if not names:
        return 1.0
    pool = np.array([[query[d]] + list(reference.scores[d]) for d in names], np.float64)  # tools x (n + 1)
    pool = np.where(np.isfinite(pool), pool, -np.inf)  # a failed score is never suspicious
    n1 = pool.shape[1]
    # per tool p of each pool member: share of the pool scoring at least as high
    ranks = (pool[:, None, :] >= pool[:, :, None]).sum(axis=2) / n1  # tools x members
    min_p = ranks.min(axis=0)
    # ties on the smallest p are common (each tool's top scorer gets 1 / (n + 1)),
    # so break them by how far beyond the pool's bulk the member lies (robust z,
    # largest over tools); both parts are symmetric in the pool, keeping validity
    z = robust_z(pool).max(axis=0)
    as_extreme = (min_p < min_p[0]) | ((min_p == min_p[0]) & (z >= z[0]))
    return float(np.count_nonzero(as_extreme) / n1)


def robust_z(pool: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 MAD) per row; std when MAD is 0, 0 when constant."""
    finite = np.where(np.isfinite(pool), pool, np.nan)
    med = np.nanmedian(finite, axis=1, keepdims=True)
    scale = 1.4826 * np.nanmedian(np.abs(finite - med), axis=1, keepdims=True)
    std = np.nanstd(finite, axis=1, keepdims=True)
    scale = np.where(scale > 0, scale, np.where(std > 0, std, np.inf))
    return np.nan_to_num((finite - med) / scale, nan=-np.inf)


def bonferroni(p_values: Iterable[float]) -> float:
    ps = list(p_values)
    return min(1.0, min(ps) * len(ps)) if ps else 1.0


def comparability(info: dict, reference: Reference) -> list[str]:
    """Warnings where the questioned photo differs from the references."""
    warnings = []
    if not reference.info:
        return ["No reference images."]
    sizes = {(r["width"], r["height"]) for r in reference.info}
    rotated = {(h, w) for w, h in sizes}
    size = (info["width"], info["height"])
    if size not in sizes and size not in rotated:
        common = max(sizes, key=lambda s: sum((r["width"], r["height"]) == s for r in reference.info))
        warnings.append(
            f"Size {size[0]}x{size[1]} matches no reference (most common {common[0]}x{common[1]}): "
            "the photo was resized or cropped, or comes from another source."
        )
    quals = [r["jpeg_quality"] for r in reference.info if r["jpeg_quality"] is not None]
    if info["jpeg_quality"] is None and quals:
        warnings.append("The photo is not a JPEG but the references are.")
    elif info["jpeg_quality"] is not None and not quals:
        warnings.append("The photo is a JPEG but the references are not.")
    elif quals and info["jpeg_quality"] is not None:
        lo, hi = min(quals), max(quals)
        if not lo - 3 <= info["jpeg_quality"] <= hi + 3:
            warnings.append(
                f"Estimated JPEG quality {info['jpeg_quality']} is outside the references' range {lo} to {hi}."
            )
    if reference.n < 19:
        warnings.append(
            f"Only {reference.n} references: the smallest possible p value is "
            f"{smallest_possible_p(reference.n):.2g}; 19 or more are needed to reach 0.05."
        )
    return warnings
