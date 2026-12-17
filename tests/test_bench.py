import json
import os

import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.bench import detectors, forge, metrics, runner
from gui.sherloq_app.core import forensics


def _photo(seed, shape=(192, 256)):
    """Textured synthetic photo: smooth gradients plus mild noise."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(30, 220, (shape[0] // 16, shape[1] // 16, 3))
    img = cv.resize(small, shape[::-1], interpolation=cv.INTER_CUBIC)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("kind", [k for k in forge.OPERATIONS if k != "double_jpeg"])
def test_operations_change_only_masked_pixels(kind):
    img, donor = _photo(1), _photo(2)
    out, mask, _ = forge.OPERATIONS[kind](img, np.random.default_rng(3), donor)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert mask.dtype == bool and 0.005 < mask.mean() < 0.3
    changed = (out != img).any(axis=2)
    assert not changed[~mask].any()
    assert changed[mask].mean() > 0.3


def test_crop_keeps_native_pixels_on_a_16_px_grid():
    img = np.arange(3000 * 2000 * 3, dtype=np.uint32).reshape(3000, 2000, 3).astype(np.uint8)
    out = forge.crop(img, 1024)
    assert out.shape == (1024, 1024, 3)
    y, x = (3000 - 1024) // 2 // 16 * 16, (2000 - 1024) // 2 // 16 * 16
    assert y % 16 == 0 and x % 16 == 0
    assert np.array_equal(out, img[y : y + 1024, x : x + 1024])
    assert forge.crop(img[:500], 1024).shape == (500, 1024, 3)


def test_double_jpeg_keeps_region_uncompressed():
    img = _photo(1)
    out, mask, params = forge.double_jpeg(img, np.random.default_rng(0))
    assert (out[mask] == img[mask]).all()
    assert (out[~mask] == forge.jpeg(img, params["q1"])[~mask]).all()


def test_copy_move_mask_covers_source_and_target():
    img = _photo(5)
    out, mask, params = forge.copy_move(img, np.random.default_rng(4))
    dy, dx = params["offset"]
    ys, xs = np.nonzero((out != img).any(axis=2))
    assert mask[ys, xs].all()
    # the changed target pixels equal the source pixels shifted back
    assert (out[ys, xs] == img[ys - dy, xs - dx]).all()


def test_generate_is_deterministic_and_complete(tmp_path):
    src = [("a", _photo(1)), ("b", _photo(2))]
    items = forge.generate(src, str(tmp_path / "d1"), [None, 90], seed=7)
    again = forge.generate(src, str(tmp_path / "d2"), [None, 90], seed=7)
    # per source: PNG has pristine + 9 types, JPEG has pristine + 10 types
    assert len(items) == 2 * (10 + 11)
    assert [i.params for i in items] == [i.params for i in again]
    for it in items:
        assert os.path.exists(tmp_path / "d1" / it.image)
        assert (it.mask is None) == (it.type == "pristine")
    manifest = json.loads((tmp_path / "d1" / "manifest.json").read_text())
    assert len(manifest) == len(items)


def test_metrics_known_cases():
    rng = np.random.default_rng(0)
    mask = np.zeros((64, 64), bool)
    mask[10:30, 10:30] = True
    assert metrics.pixel_auc(mask.astype(float), mask) == 1.0
    assert metrics.pixel_auc(-mask.astype(float), mask) == 0.0
    assert abs(metrics.pixel_auc(rng.random((64, 64)), mask) - 0.5) < 0.05
    assert metrics.best_f1(mask.astype(float), mask) == 1.0
    assert metrics.pixel_auc(np.zeros((4, 4)), np.zeros((4, 4), bool)) is None
    assert metrics.image_auc([3, 4], [1, 2]) == 1.0


def test_pipeline_with_perfect_and_real_detectors(tmp_path, monkeypatch):
    data = tmp_path / "data"
    forge.generate([("a", _photo(1)), ("b", _photo(2))], str(data), [None, 90], seed=1)

    def oracle(img):  # cheats by reading the mask back: must score perfectly
        return oracle.mask, float(oracle.mask.any())

    real_run = runner.run

    monkeypatch.setitem(detectors.DETECTORS, "oracle", detectors.Detector("oracle", "test", "mask", oracle))
    items = {i.id: i for i in forge.read_manifest(str(data))}
    orig_imread = cv.imread

    def imread(path, flag=None):  # remember the mask of the image being read
        img = orig_imread(path, flag) if flag is not None else orig_imread(path)
        if "/images/" in path.replace("\\", "/"):  # Windows joins with backslashes
            item = items[os.path.splitext(os.path.basename(path))[0]]
            oracle.mask = np.zeros(img.shape[:2], np.float32)
            if item.mask:
                oracle.mask = (orig_imread(str(data / item.mask), cv.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        return img

    monkeypatch.setattr(runner.cv, "imread", imread)
    rows = real_run(str(data), ["oracle", "ela", "minmax", "wavelet_noise", "jpeg_ghost", "copy_move"], str(tmp_path / "maps"))
    assert not [r for r in rows if r.get("error")]
    s = runner.summarize(rows)
    assert s["pixel_auc"]["oracle"]["all"][0] == 1.0
    assert s["image_auc"]["oracle"]["all"][0] == 1.0
    for d in ("ela", "minmax", "wavelet_noise", "jpeg_ghost", "copy_move"):
        v = s["pixel_auc"][d]["all"][0]
        assert v is not None and 0.0 <= v <= 1.0
    md = runner.markdown(s)
    assert "| oracle | 1.00" in md
    runner.write_csv(rows, str(tmp_path / "r.csv"))
    assert len(runner.read_csv(str(tmp_path / "r.csv"))) == len(rows)
    assert len(os.listdir(tmp_path / "maps")) == len(rows)


def _minmax_reference(im):
    """The original per pixel implementation from the Min/Max widget."""
    shape = (im.shape[0] - 2, im.shape[1] - 2, 3, 3)
    patches = np.lib.stride_tricks.as_strided(im, shape=shape, strides=2 * im.strides).reshape((-1, 3, 3))
    mask = np.full((3, 3), 255, np.uint8)
    mask[1, 1] = 0
    out = []
    for p in patches:
        lo, hi, _, _ = cv.minMaxLoc(p, mask)
        out.append(-1 if p[1, 1] < lo else (1 if p[1, 1] > hi else 0))
    out = cv.copyMakeBorder(np.array(out).reshape(shape[:-2]), 1, 1, 1, 1, cv.BORDER_CONSTANT)
    return out == -1, out == 1


def test_minmax_matches_original_loop():
    img = _photo(3, (60, 80))
    for im in (cv.cvtColor(img, cv.COLOR_BGR2GRAY), np.sqrt((img.astype(np.float64) ** 2).sum(2))):
        lo, hi = forensics.minmax_extrema(im)
        rlo, rhi = _minmax_reference(np.ascontiguousarray(im))
        assert (lo == rlo).all() and (hi == rhi).all()


def test_ghost_blocks_has_no_nan():
    blk = forensics.ghost_blocks(_photo(1), [50, 70, 90])
    assert blk.shape == (192 // 16, 256 // 16, 3) and np.isfinite(blk).all()
