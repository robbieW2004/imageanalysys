import cv2 as cv
import numpy as np

from gui.sherloq_app.core import dimples as D
from gui.sherloq_app.core.jpeg import get_tables

C = cv.dct(np.eye(8), flags=cv.DCT_ROWS).T  # C[u, x]: 8 point DCT basis


def _natural(seed, shape=(512, 768)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 24, shape[1] // 24, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 12, img.shape).astype(np.float32), (0, 0), 0.7) + rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _camera_jpeg(bgr, quality=90, direct=np.floor):
    """Encode and decode like a camera whose DCT rounds down (or up): the
    coefficients are floored before rounding quantization."""
    h, w = (s // 8 * 8 for s in bgr.shape[:2])
    ycc = cv.cvtColor(bgr[:h, :w], cv.COLOR_BGR2YCrCb).astype(np.float64) - 128
    tables = get_tables(quality)
    out = np.empty_like(ycc)
    for ch in range(3):
        q = tables[:, :, 0 if ch == 0 else 1]
        b = ycc[:, :, ch].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
        c = np.einsum("ux,...xy,vy->...uv", C, b, C)
        k = np.round(direct(c) / q)
        d = np.einsum("ux,...uv,vy->...xy", C, k * q, C)
        out[:, :, ch] = d.transpose(0, 2, 1, 3).reshape(h, w)
    out = np.clip(np.round(out + 128), 0, 255).astype(np.uint8)
    return cv.cvtColor(out, cv.COLOR_YCrCb2BGR)


def _libjpeg(img, q):
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)


def test_no_dimple_without_directed_rounding():
    img = _natural(1)
    for im in (img, _libjpeg(img, 50), _libjpeg(img, 90), _camera_jpeg(img, 90, np.round)):
        d = D.analyse(im)
        assert not d.present, (abs(d.t[d.best]), d.ratio)
    assert "No JPEG dimple" in D.analyse(img).summary()
    assert not D.score_map(img).any()


def test_floor_and_ceiling_dimples_and_the_crop():
    img = _natural(2)
    dark = D.analyse(_camera_jpeg(img, 90, np.floor))
    assert dark.present and dark.best == (0, 0) and dark.sign == -1
    bright = D.analyse(_camera_jpeg(img, 75, np.ceil))
    assert bright.present and bright.best == (0, 0) and bright.sign == 1
    cropped = D.analyse(_camera_jpeg(img, 90)[3:, 5:])
    assert cropped.present and cropped.best == (5, 3)
    assert "3 row(s) and 5 column(s)" in cropped.summary()
    # editors round to nearest: the camera's dimple survives a high quality resave
    assert D.analyse(_libjpeg(_camera_jpeg(img, 90), 90)).best == (0, 0)


def test_pasted_region_lacks_the_dimple():
    cam = _camera_jpeg(_natural(3), 90)
    other = _natural(4)
    forged = cam.copy()
    y0, y1, x0, x1 = 192, 384, 256, 512
    forged[y0:y1, x0:x1] = other[y0:y1, x0:x1]
    forged = _libjpeg(forged, 95)
    score = D.score_map(forged)
    inside = np.zeros(score.shape, bool)
    inside[y0 + 32 : y1 - 32, x0 + 32 : x1 - 32] = True
    assert score[inside].mean() > 0.6
    assert score[~inside].mean() < 0.15


def test_region_from_another_grid_is_flagged_as_moved():
    cam = _camera_jpeg(_natural(5), 90)
    donor = _camera_jpeg(_natural(6), 90)
    forged = cam.copy()
    forged[192:384, 256:512] = donor[195:387, 261:517]  # pasted 3 rows and 5 columns off the grid
    d = D.analyse(forged)
    assert d.present and d.best == (0, 0)
    moved = D.expand(d.moved.astype(float), forged.shape[:2], d.step)
    assert np.nanmean(moved[224:352, 288:480]) > 0.5
    assert np.nanmean(moved[:128]) == 0


def test_small_and_gray_images():
    assert not D.analyse(np.zeros((40, 40), np.uint8)).present
    gray = cv.cvtColor(_camera_jpeg(_natural(7), 90), cv.COLOR_BGR2GRAY)
    assert D.analyse(gray).present
