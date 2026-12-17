"""Synthetic forgeries with exact ground truth masks.

Every operation takes a clean BGR uint8 image and a numpy Generator and returns
``(forged, mask, params)``: ``mask`` is a bool array that is True exactly where
the forgery changed the image content, ``params`` records what was done so a
result can be traced back.

Conventions:

* Copy-move masks cover both the copied target and its source, because a
  copy-move detector cannot know which of the two is the duplicate.
* ``double_jpeg`` produces an image that must be saved as JPEG: the untouched
  area is compressed twice (first at ``q1``, then at the final quality), the
  pasted region only once.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable

import cv2 as cv
import numpy as np

AREA = (0.02, 0.08)  # region size as a fraction of the image area


# Regions ------------------------------------------------------------------


def random_region(shape: tuple[int, int], rng: np.random.Generator, area=AREA, margin: int = 8) -> np.ndarray:
    """Random rectangle, ellipse or polygon covering ``area`` of the image."""
    h, w = shape
    frac = rng.uniform(*area)
    target = frac * h * w
    aspect = rng.uniform(0.6, 1.6)
    rh = int(np.clip(np.sqrt(target / aspect), 8, h - 2 * margin))
    rw = int(np.clip(target / rh, 8, w - 2 * margin))
    y = int(rng.integers(margin, h - rh - margin + 1))
    x = int(rng.integers(margin, w - rw - margin + 1))
    mask = np.zeros(shape, np.uint8)
    kind = rng.choice(["rect", "ellipse", "polygon"])
    if kind == "rect":
        mask[y : y + rh, x : x + rw] = 1
    elif kind == "ellipse":
        cv.ellipse(mask, (x + rw // 2, y + rh // 2), (rw // 2, rh // 2), 0, 0, 360, 1, -1)
    else:
        n = int(rng.integers(5, 9))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(0.6, 1.0, n)
        cx, cy = x + rw / 2, y + rh / 2
        pts = np.stack([cx + rad * np.cos(ang) * rw / 2, cy + rad * np.sin(ang) * rh / 2], 1)
        cv.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    if mask.sum() < 64:  # degenerate polygon, fall back to the rectangle
        mask[y : y + rh, x : x + rw] = 1
    return mask.astype(bool)


def _paste(dst: np.ndarray, src: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = dst.copy()
    out[mask] = src[mask]
    return out


def jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    buf = cv.imencode(".jpg", image, [int(cv.IMWRITE_JPEG_QUALITY), int(quality)])[1]
    return cv.imdecode(buf, cv.IMREAD_UNCHANGED)


# Operations ---------------------------------------------------------------


def splice(img, rng, donor):
    """Region taken from another photo (resized to the target size)."""
    mask = random_region(img.shape[:2], rng)
    d = cv.resize(donor, (img.shape[1], img.shape[0]), interpolation=cv.INTER_AREA)
    if d.ndim == 2 and img.ndim == 3:
        d = cv.cvtColor(d, cv.COLOR_GRAY2BGR)
    return _paste(img, d, mask), mask, {}


def copy_move(img, rng, donor=None, tries: int = 50):
    """Region duplicated elsewhere in the same image (pure translation)."""
    h, w = img.shape[:2]
    for _ in range(tries):
        src = random_region((h, w), rng)
        ys, xs = np.nonzero(src)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        dy = int(rng.integers(-y0, h - y1))
        dx = int(rng.integers(-x0, w - x1))
        dst = np.zeros_like(src)
        dst[ys + dy, xs + dx] = True
        if not (dst & src).any() and abs(dy) + abs(dx) > 0:
            out = img.copy()
            out[ys + dy, xs + dx] = img[ys, xs]
            return out, dst | src, {"offset": [dy, dx]}
    raise RuntimeError("could not place a non overlapping copy")


# Edits applied inside a given mask. The dataset operations below draw a random
# region and call these; the blind spot map plants them on a grid.


def edit_resample(img, mask, rng):
    ys, xs = np.nonzero(mask)
    cy, cx = float(ys.mean()), float(xs.mean())
    factor = float(rng.choice([rng.uniform(0.7, 0.87), rng.uniform(1.15, 1.5)]))
    m = cv.getRotationMatrix2D((cx, cy), 0.0, factor)
    warped = cv.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
    return _paste(img, warped, mask), {"factor": round(factor, 3)}


def edit_median(img, mask, rng):
    k = int(rng.choice([3, 5]))
    return _paste(img, cv.medianBlur(img, k), mask), {"kernel": k}


def edit_contrast(img, mask, rng):
    gamma = float(rng.choice([rng.uniform(0.6, 0.8), rng.uniform(1.25, 1.6)]))
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255 + 0.5, 0, 255).astype(np.uint8)
    return _paste(img, cv.LUT(img, lut), mask), {"gamma": round(gamma, 3)}


def edit_noise(img, mask, rng):
    sigma = float(rng.uniform(3, 8))
    noisy = np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    return _paste(img, noisy, mask), {"sigma": round(sigma, 2)}


def edit_recompress(img, mask, rng):
    """Region replaced by a JPEG compressed copy of itself (different history)."""
    q = int(rng.choice([50, 60, 70, 80]))
    return _paste(img, jpeg(img, q), mask), {"q": q}


def edit_relight(img, mask, rng):
    """Region recoloured as if lit by a warmer or cooler light (von Kries
    channel gains, luminance kept), like an object pasted from another scene."""
    d = float(rng.uniform(0.08, 0.2)) * (1 if rng.random() < 0.5 else -1)
    gains = np.array([1 - d, 1.0, 1 + d])  # BGR: positive d is warmer
    gains /= 0.114 * gains[0] + 0.587 * gains[1] + 0.299 * gains[2]
    out = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return _paste(img, out, mask), {"gains_bgr": [round(float(x), 3) for x in gains]}


def edit_blur(img, mask, rng):
    """Region Gaussian blurred (a seam or detail smoothed away)."""
    s = float(rng.uniform(1.0, 2.5))
    return _paste(img, cv.GaussianBlur(img, (0, 0), s), mask), {"sigma": round(s, 2)}


def edit_sharpen(img, mask, rng):
    """Region sharpened by unsharp masking."""
    s, amount = float(rng.uniform(1.0, 2.0)), float(rng.uniform(0.8, 2.0))
    f = img.astype(np.float32)
    out = np.clip(f + amount * (f - cv.GaussianBlur(f, (0, 0), s)), 0, 255).astype(np.uint8)
    return _paste(img, out, mask), {"sigma": round(s, 2), "amount": round(amount, 2)}


EDITS: dict[str, Callable] = {
    "resample": edit_resample,
    "median": edit_median,
    "contrast": edit_contrast,
    "noise": edit_noise,
    "recompress": edit_recompress,
    "relight": edit_relight,
    "blur": edit_blur,
    "sharpen": edit_sharpen,
}


def _random_edit(kind):
    def op(img, rng, donor=None):
        mask = random_region(img.shape[:2], rng)
        out, params = EDITS[kind](img, mask, rng)
        return out, mask, params

    op.__name__ = kind
    op.__doc__ = EDITS[kind].__doc__
    return op


resample = _random_edit("resample")
resample.__doc__ = "Region rescaled in place (zoom about the region centre)."
median = _random_edit("median")
median.__doc__ = "Region median filtered."
contrast = _random_edit("contrast")
contrast.__doc__ = "Region gamma corrected."
noise = _random_edit("noise")
noise.__doc__ = "Gaussian noise added to a region."
relight = _random_edit("relight")
relight.__doc__ = "Region recoloured as if under a different light."
blur = _random_edit("blur")
blur.__doc__ = "Region Gaussian blurred."
sharpen = _random_edit("sharpen")
sharpen.__doc__ = "Region sharpened by unsharp masking."


def double_jpeg(img, rng, donor=None):
    """Whole image compressed at q1, then an uncompressed region pasted back."""
    mask = random_region(img.shape[:2], rng)
    q1 = int(rng.choice([50, 60, 70, 80]))
    return _paste(jpeg(img, q1), img, mask), mask, {"q1": q1}


OPERATIONS: dict[str, Callable] = {
    "splice": splice,
    "copy_move": copy_move,
    "resample": resample,
    "median": median,
    "contrast": contrast,
    "noise": noise,
    "relight": relight,
    "blur": blur,
    "sharpen": sharpen,
    "double_jpeg": double_jpeg,
}
NEEDS_JPEG = {"double_jpeg"}


# Dataset generation -------------------------------------------------------


@dataclass
class Item:
    id: str
    image: str
    mask: str | None
    type: str  # "pristine" or an OPERATIONS key
    quality: int | None  # final JPEG quality, None for lossless PNG
    source: str
    params: dict


def load_sources(folder: str, max_size: int = 1024) -> list[tuple[str, np.ndarray]]:
    """Read clean photos, downscaling so the longest side is at most ``max_size``."""
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    out = []
    for name in sorted(os.listdir(folder)):
        if os.path.splitext(name)[1].lower() not in exts:
            continue
        img = cv.imread(os.path.join(folder, name), cv.IMREAD_COLOR)
        if img is None:
            continue
        out.append((os.path.splitext(name)[0], fit(img, max_size)))
    return out


def fit(img: np.ndarray, max_size: int) -> np.ndarray:
    scale = max_size / max(img.shape[:2])
    if scale < 1:
        img = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    return img


def crop(img: np.ndarray, size: int) -> np.ndarray:
    """Centre crop of at most ``size`` px a side, without resampling.

    The offset is a multiple of 16, so the colour filter array phase and the
    camera's JPEG grid (8 px, 16 px with chroma subsampling) stay where they were.
    """
    h, w = img.shape[:2]
    ch, cw = min(h, size), min(w, size)
    y, x = (h - ch) // 2 // 16 * 16, (w - cw) // 2 // 16 * 16
    return img[y : y + ch, x : x + cw].copy()


def generate(
    sources: list[tuple[str, np.ndarray]],
    out_dir: str,
    qualities: list[int | None] = (None, 95, 80),
    types: list[str] = tuple(OPERATIONS),
    seed: int = 0,
) -> list[Item]:
    """Write one pristine copy and one forgery per type for every source and quality.

    Layout: ``out_dir/images``, ``out_dir/masks`` (PNG, 255 = forged) and
    ``out_dir/manifest.json``.
    """
    if len(sources) < 2 and "splice" in types:
        raise ValueError("splicing needs at least 2 source images")
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)
    rng = np.random.default_rng(seed)
    items: list[Item] = []
    for si, (name, img) in enumerate(sources):
        for quality in qualities:
            qtag = "png" if quality is None else f"q{quality}"
            for kind in ("pristine",) + tuple(types):
                if kind in NEEDS_JPEG and quality is None:
                    continue
                if kind == "pristine":
                    forged, mask, params = img, None, {}
                else:
                    donor_name, donor = sources[(si + 1 + int(rng.integers(len(sources) - 1))) % len(sources)]
                    forged, mask, params = OPERATIONS[kind](img, rng, donor)
                    if kind == "splice":
                        params["donor"] = donor_name
                item_id = f"{name}_{qtag}_{kind}"
                ext = ".png" if quality is None else ".jpg"
                rel_img = os.path.join("images", item_id + ext)
                if quality is None:
                    cv.imwrite(os.path.join(out_dir, rel_img), forged)
                else:
                    cv.imwrite(os.path.join(out_dir, rel_img), forged, [int(cv.IMWRITE_JPEG_QUALITY), quality])
                rel_mask = None
                if mask is not None:
                    rel_mask = os.path.join("masks", item_id + ".png")
                    cv.imwrite(os.path.join(out_dir, rel_mask), mask.astype(np.uint8) * 255)
                items.append(Item(item_id, rel_img, rel_mask, kind, quality, name, params))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump([item.__dict__ for item in items], f, indent=1)
    return items


def read_manifest(data_dir: str) -> list[Item]:
    with open(os.path.join(data_dir, "manifest.json")) as f:
        return [Item(**d) for d in json.load(f)]
