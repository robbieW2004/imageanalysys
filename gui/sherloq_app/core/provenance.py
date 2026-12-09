"""Donor search: find the photo a region (or a whole image) was taken from.

A spliced region comes from some donor photo; when the analyst has a set of
candidate photos (the suspect's camera roll, a seized folder, the results of
a reverse image search) the donor can be found by matching local features:
the donor shows the same content, possibly scaled, rotated, recompressed or
colour adjusted (image provenance analysis, D. Moreira et al., "Image
Provenance Analysis at Scale", IEEE Transactions on Image Processing 27(12),
2018).

Method: RootSIFT descriptors (R. Arandjelovic and A. Zisserman, "Three
things everyone should know to improve object retrieval", CVPR 2012) of the
query region and of every candidate, Lowe's ratio test, then a RANSAC
similarity (scale, rotation, shift) between query and candidate. The score
is the number of distinct inlier points; unrelated photos reach only a few
chance inliers, so a candidate needs MIN_INLIERS of them. The transform also
tells where the region sits in the donor and by how much it was scaled and
turned before pasting.

No Qt dependency.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import cv2 as cv
import numpy as np

WORK = 1600  # long side at which candidates are described, pixels
QUERY_MIN = 480  # small query regions are upsampled to at least this long side
FEATURES = 8000
RATIO = 0.8
RANSAC_PX = 4.0  # reprojection threshold at the working scale
MIN_INLIERS = 8
MIN_SCALE = 0.05  # transforms that shrink or enlarge more than 20 times are degenerate
EXTENSIONS = (".jpg", ".jpeg", ".jfif", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic")


@dataclass
class Features:
    points: np.ndarray  # (n, 2) in full image pixels
    descriptors: np.ndarray  # (n, 128) RootSIFT, float32
    size: tuple[int, int]  # full image (width, height)
    scale: float  # working pixels per full image pixel


def _rootsift(desc: np.ndarray) -> np.ndarray:
    desc = desc.astype(np.float32)
    desc /= np.maximum(desc.sum(1, keepdims=True), 1e-7)
    return np.sqrt(desc)


def _sift(gray: np.ndarray, s: float, offset) -> tuple[np.ndarray, np.ndarray]:
    work = cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA if s < 1 else cv.INTER_CUBIC) if s != 1 else gray
    kp, desc = cv.SIFT_create(nfeatures=FEATURES).detectAndCompute(work, None)
    if desc is None or not kp:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    return np.array([k.pt for k in kp], np.float64) / s + offset, _rootsift(desc)


def extract(image: np.ndarray, roi: tuple[int, int, int, int] | None = None, long_side: int = WORK) -> Features:
    """Features of the image, or of roi = (x, y, w, h) with points in full image coordinates.

    Candidates are described at the working scale (long side WORK). A region
    is described at the scale its image would have as a candidate, so that its
    features have counterparts in a donor of similar resolution, and once more
    at twice that scale (at least QUERY_MIN pixels across) for donors stored
    at a higher resolution or regions enlarged before pasting."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h_full, w_full = gray.shape[:2]
    base = min(1.0, long_side / max(h_full, w_full))
    if roi is None:
        pts, desc = _sift(gray, base, (0.0, 0.0))
        return Features(pts, desc, (w_full, h_full), base)
    x0, y0, w, h = (int(round(v)) for v in roi)
    x0, y0 = max(x0, 0), max(y0, 0)
    crop = gray[y0 : y0 + h, x0 : x0 + w]
    if crop.size == 0:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32), (w_full, h_full), base)
    scales = [base, max(2 * base, min(QUERY_MIN / max(crop.shape), 4.0))]
    parts = [_sift(crop, s, (x0, y0)) for s in scales if max(crop.shape) * s >= 32]
    if not parts:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32), (w_full, h_full), base)
    return Features(np.concatenate([p for p, _ in parts]), np.concatenate([d for _, d in parts]), (w_full, h_full), base)


def read(path: str) -> np.ndarray | None:
    """Colour image from any path (unicode safe), decoded at a reduced size when large."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    img = cv.imdecode(data, cv.IMREAD_COLOR)
    if img is None:
        try:  # formats OpenCV cannot decode (HEIC with a plugin, some TIFF)
            from PIL import Image

            with Image.open(path) as im:
                img = cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR)
        except Exception:  # noqa: BLE001
            return None
    return img


def describe(path: str) -> Features | None:
    img = read(path)
    return extract(img) if img is not None else None


def list_images(folder: str) -> list[str]:
    out = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(EXTENSIONS):
                out.append(os.path.join(root, f))
    return out


def index(
    paths: list[str],
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    workers: int | None = None,
) -> dict[str, Features]:
    """Features of every readable image; OpenCV releases the GIL, so threads run in parallel."""
    out: dict[str, Features] = {}
    workers = workers or min(8, os.cpu_count() or 2)
    with ThreadPoolExecutor(workers) as pool:
        futures = {p: pool.submit(describe, p) for p in paths}
        for k, (p, fut) in enumerate(futures.items()):
            if cancelled is not None and cancelled():
                for f in futures.values():
                    f.cancel()
                break
            feats = fut.result()
            if feats is not None and len(feats.points):
                out[p] = feats
            if progress is not None:
                progress(k + 1, len(paths))
    return out


@dataclass
class Match:
    path: str
    inliers: int  # distinct donor points explained by one similarity transform
    matches: int  # ratio test survivors
    transform: np.ndarray  # 2 x 3, query full pixels -> candidate full pixels
    query_points: np.ndarray = field(repr=False)  # inlier pairs
    donor_points: np.ndarray = field(repr=False)

    @property
    def scale(self) -> float:
        """Donor size / query size: above 1 the region was shrunk before pasting."""
        return float(np.hypot(self.transform[0, 0], self.transform[1, 0]))

    @property
    def angle(self) -> float:
        """Rotation applied to the region when it was pasted, degrees,
        counter-clockwise on screen (the query to donor transform turns it back)."""
        return float(np.degrees(np.arctan2(self.transform[1, 0], self.transform[0, 0])))

    def donor_outline(self, roi: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = roi
        c = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
        return c @ self.transform[:, :2].T + self.transform[:, 2]


_FLANN = dict(algorithm=1, trees=4)  # KD-tree


def match(query: Features, cand: Features, path: str = "", min_inliers: int = MIN_INLIERS) -> Match | None:
    if len(query.points) < 3 or len(cand.points) < 3:
        return None
    matcher = cv.FlannBasedMatcher(_FLANN, dict(checks=64))
    knn = matcher.knnMatch(query.descriptors, cand.descriptors, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    # one to one: on repetitive texture many query points pick the same donor
    # point, and RANSAC then prefers a collapsed transform through it
    best: dict[int, cv.DMatch] = {}
    for m in good:
        if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
            best[m.trainIdx] = m
    good = list(best.values())
    if len(good) < max(3, min_inliers):
        return None
    q = query.points[[m.queryIdx for m in good]]
    d = cand.points[[m.trainIdx for m in good]]
    M, mask = cv.estimateAffinePartial2D(
        q.astype(np.float32), d.astype(np.float32), method=cv.RANSAC, ransacReprojThreshold=RANSAC_PX / cand.scale, maxIters=4000, confidence=0.999
    )
    if M is None or not MIN_SCALE < np.hypot(M[0, 0], M[1, 0]) < 1 / MIN_SCALE:
        return None
    inl = mask.ravel().astype(bool)
    # distinct points: many query points matched onto one donor point count once
    di = np.unique(np.round(d[inl] * cand.scale).astype(np.int64), axis=0)
    qi = np.unique(np.round(q[inl]).astype(np.int64), axis=0)
    n = int(min(len(di), len(qi)))
    if n < min_inliers:
        return None
    return Match(path, n, len(good), M.astype(np.float64), q[inl], d[inl])


def search(
    query: Features,
    candidates: dict[str, Features],
    min_inliers: int = MIN_INLIERS,
    exclude: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[Match]:
    """Candidates that contain the query, best first."""
    out = []
    items = [(p, f) for p, f in candidates.items() if exclude is None or os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(exclude))]
    for k, (p, f) in enumerate(items):
        if cancelled is not None and cancelled():
            break
        m = match(query, f, p, min_inliers)
        if m is not None:
            out.append(m)
        if progress is not None:
            progress(k + 1, len(items))
    return sorted(out, key=lambda m: -m.inliers)
