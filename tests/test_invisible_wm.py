"""Tests for the invisible-watermark (dwtDct) reader."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import invisible_wm as WM


def natural(seed=0, h=512, w=512):
    """A smooth, textured colour image standing in for a photo."""
    rng = np.random.default_rng(seed)
    base = rng.normal(128, 40, (h // 16, w // 16, 3))
    img = cv.resize(base, (w, h), interpolation=cv.INTER_CUBIC)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_clean_image_has_no_mark():
    res = WM.analyse(natural(1))
    assert not res.found
    assert res.match is None and res.cropped is None


def test_sdxl_mark_is_named():
    res = WM.analyse(WM.embed(natural(2), WM.SDXL_BITS))
    assert res.found
    assert res.match is not None and "XL" in res.match[0]
    assert res.length == 48


def test_sd1_mark_reads_text():
    res = WM.analyse(WM.embed(natural(3, 640, 640), WM.SD1_BITS))
    assert res.match is not None and "v1" in res.match[0]
    assert res.length == 136
    assert res.text().startswith("Stable")


def test_unknown_message_is_found_and_read():
    bits = [1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0]
    res = WM.analyse(WM.embed(natural(4), bits))
    assert res.found and res.match is None
    assert res.length == 32
    assert int(np.sum(res.bits != np.asarray(bits))) <= 2


def test_cropped_mark_is_found():
    marked = WM.embed(natural(5, 768, 768), WM.SDXL_BITS)
    res = WM.analyse(marked[3:, 5:])
    assert res.cropped is not None and "XL" in res.cropped[0]
    assert (res.cropped[2], res.cropped[3]) == (5, 3)


def test_residue_peaks_on_marked_grid():
    marked = WM.embed(natural(6), WM.SDXL_BITS)
    g = WM.residue_grid(WM.u_plane(marked))
    assert WM.residue_excess(g, 0, 0) > WM.RESIDUE_MIN
    g0 = WM.residue_grid(WM.u_plane(natural(6)))
    assert abs(WM.residue_excess(g0, 0, 0)) < WM.RESIDUE_MIN


def test_small_image_is_skipped():
    res = WM.analyse(natural(7, 128, 128))
    assert not res.found and res.blocks == 0
    assert "256" in res.summary()


def test_embed_is_invisible():
    img = natural(8)
    marked = WM.embed(img, WM.SDXL_BITS)
    mse = np.mean((img.astype(float) - marked) ** 2)
    assert 10 * np.log10(255**2 / mse) > 35
