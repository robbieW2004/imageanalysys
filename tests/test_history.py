import cv2 as cv
import numpy as np
import pytest

from gui.sherloq_app.bench.forge import jpeg
from gui.sherloq_app.core import history as H
from gui.sherloq_app.core import jpeg as J


def _photo(seed=0, shape=(384, 512)):
    """Smooth random scene with texture, a stand in for a natural photo."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 32, shape[1] // 32, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("q", [40, 65, 80, 90])
def test_quality_from_pixels(q):
    found, ratio = J.quality_from_pixels(jpeg(_photo(), q))
    assert found == q and ratio > 1.3


def test_quality_from_pixels_none_for_lossless():
    assert J.quality_from_pixels(_photo())[0] is None


def test_quality_from_file_tables(tmp_path):
    p = str(tmp_path / "x.jpg")
    cv.imwrite(p, _photo(), [cv.IMWRITE_JPEG_QUALITY, 77])
    tables = J.file_tables(p)
    assert J.ijg_quality_from_tables(tables[0], tables[1]) == (77, 0.0)
    assert J.estimate_qf(None, p) == 77
    png = str(tmp_path / "x.png")
    cv.imwrite(png, _photo())
    assert J.file_tables(png) is None
    assert J.estimate_qf(_photo(), png) == 101  # Noiseprint's "uncompressed"


def test_block_grid_finds_crop_offset():
    img = jpeg(_photo(1), 70)[3:, 5:]
    g = H.block_grid(cv.cvtColor(img, cv.COLOR_BGR2GRAY))
    assert g.present and g.offset == (5, 3)
    clean = H.block_grid(cv.cvtColor(_photo(1), cv.COLOR_BGR2GRAY))
    assert not clean.present


def test_no_hidden_grid_after_single_compression():
    img = jpeg(_photo(2), 85)
    assert not H.block_grid(cv.cvtColor(img, cv.COLOR_BGR2GRAY), exclude_aligned=True).present


def test_resampling_detects_upscale():
    img = cv.resize(_photo(3), None, fx=1.25, fy=1.25, interpolation=cv.INTER_LINEAR)
    r = H.resampling(cv.cvtColor(img, cv.COLOR_BGR2GRAY))
    assert r.strength == "strong"
    assert 1.25 in r.scale_candidates()
    assert H.resampling(cv.cvtColor(_photo(3), cv.COLOR_BGR2GRAY)).strength == "none"


def test_reconstruct_crop_then_png(tmp_path):
    p = str(tmp_path / "c.png")
    cv.imwrite(p, jpeg(_photo(4), 70)[3:, 5:])
    h = H.reconstruct(cv.imread(p), p)
    titles = [s.title for s in h.steps]
    assert titles[0].startswith("Compressed as JPEG at about quality 70")
    assert "Cropped" in titles and titles[-1] == "Saved as PNG"
    assert "Not visible" in H.as_text(h)


def test_reconstruct_single_jpeg(tmp_path):
    p = str(tmp_path / "a.jpg")
    cv.imwrite(p, _photo(5), [cv.IMWRITE_JPEG_QUALITY, 85])
    h = H.reconstruct(cv.imread(p), p)
    assert [s.title for s in h.steps] == ["Saved as JPEG"]
    assert "quality 85" in h.steps[0].detail and "4:2:0" in h.steps[0].detail


def test_block_strips_recompress_exactly_like_the_full_image():
    gray = cv.cvtColor(_photo(4, (803, 517)), cv.COLOR_BGR2GRAY)
    strips = J.block_strips(gray, 517 * 8 * 20)
    assert strips.shape == (160, 517)
    rows = np.linspace(0, 803 // 8 - 1, 20).round().astype(int) * 8
    for q in (35, 90):
        full = J.compress_jpg(gray, q, False)[rows[:, None] + np.arange(8)].reshape(-1, 517)
        assert np.array_equal(J.compress_jpg(strips, q, False), full)
    assert J.block_strips(gray, gray.size) is gray


@pytest.mark.parametrize("q", [55, 85])
def test_quality_from_pixels_on_strips(q):
    big = jpeg(_photo(5, (1536, 1024)), q)
    full = J.loss_curve(big, normalize=False, max_pixels=0)
    part = J.loss_curve(big, normalize=False, max_pixels=1 << 18)
    assert int(np.argmax([J.dip_ratio(full, i) for i in range(1, 99)])) == int(
        np.argmax([J.dip_ratio(part, i) for i in range(1, 99)])
    ) == q - 2
