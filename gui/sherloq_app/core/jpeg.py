import os

import cv2 as cv
import numpy as np

DCT_SIZE = 8
TABLE_SIZE = DCT_SIZE ** 2
ZIG_ZAG = [
    [0, 0],
    [0, 1],
    [1, 0],
    [2, 0],
    [1, 1],
    [0, 2],
    [0, 3],
    [1, 2],
    [2, 1],
    [3, 0],
    [4, 0],
    [3, 1],
    [2, 2],
    [1, 3],
    [0, 4],
    [0, 5],
    [1, 4],
    [2, 3],
    [3, 2],
    [4, 1],
    [5, 0],
    [6, 0],
    [5, 1],
    [4, 2],
    [3, 3],
    [2, 4],
    [1, 5],
    [0, 6],
    [0, 7],
    [1, 6],
    [2, 5],
    [3, 4],
    [4, 3],
    [5, 2],
    [6, 1],
    [7, 0],
    [7, 1],
    [6, 2],
    [5, 3],
    [4, 4],
    [3, 5],
    [2, 6],
    [1, 7],
    [2, 7],
    [3, 6],
    [4, 5],
    [5, 4],
    [6, 3],
    [7, 2],
    [7, 3],
    [6, 4],
    [5, 5],
    [4, 6],
    [3, 7],
    [4, 7],
    [5, 6],
    [6, 5],
    [7, 4],
    [7, 5],
    [6, 6],
    [5, 7],
    [6, 7],
    [7, 6],
    [7, 7],
]


def compress_jpg(image, quality, color=True):
    _, buffer = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, quality])
    return cv.imdecode(buffer, cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE)


def block_strips(gray, max_pixels=1 << 22):
    """Evenly spaced rows of whole 8x8 blocks, stacked, with at most about
    ``max_pixels`` pixels.

    A grayscale JPEG codes every block on its own (only the lossless DC
    prediction links them), so each kept block recompresses to exactly the
    pixels it has in the full image: a per block statistic over the strips is
    a sample of the same statistic over the whole image."""
    h, w = gray.shape[:2]
    strips = h // 8
    keep = max(1, max_pixels // max(8 * w, 1))
    if strips <= keep:
        return gray
    rows = np.linspace(0, strips - 1, keep).round().astype(int) * 8
    return np.ascontiguousarray((gray[rows[:, None] + np.arange(8)]).reshape(-1, *gray.shape[1:]))


def loss_curve(image, qualities=tuple(range(1, 101)), normalize=True, max_pixels=1 << 22):
    """Mean absolute difference after recompression at each quality (gray).

    Images above ``max_pixels`` are measured on :func:`block_strips`."""
    x = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if len(image.shape) > 2 else image
    if max_pixels:
        x = block_strips(x, max_pixels)

    def loss(q):
        return cv.mean(cv.absdiff(compress_jpg(x, q, False), x))[0]

    from concurrent.futures import ThreadPoolExecutor  # OpenCV releases the GIL

    with ThreadPoolExecutor(max_workers=max(1, min(len(qualities), os.cpu_count() or 1))) as pool:
        c = np.array(list(pool.map(loss, qualities)))
    if normalize:
        c = cv.normalize(c, None, 0, 1, cv.NORM_MINMAX).flatten()
    return c


def get_tables(quality):
    luma = np.array(
        [
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ]
    )
    chroma = np.array(
        [
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ]
    )
    quality = np.clip(quality, 1, 100)
    if quality < 50:
        quality = 5000 / quality
    else:
        quality = 200 - quality * 2
    tables = np.concatenate((luma[:, :, np.newaxis], chroma[:, :, np.newaxis]), axis=2)
    tables = (tables * quality + 50) / 100
    return np.clip(tables, 1, 255).astype(int)


# Quality estimation ---------------------------------------------------------
#
# Two sources, best first:
# 1. The file's own quantization tables, matched against the IJG (libjpeg)
#    formula for qualities 1 to 100. Exact for files written by libjpeg based
#    encoders such as OpenCV and Pillow; camera firmware and some editors use
#    their own tables, which then get the nearest IJG quality.
# 2. Pixels only: recompress at every quality and find the sharpest dip in
#    the difference curve. Recompressing at the quality the image was last
#    saved with reproduces it almost exactly, so the curve drops at that
#    quality and rises again on both sides. (The global minimum is useless:
#    quality 100 changes any image very little.)


def ijg_quality_from_tables(luma: np.ndarray, chroma: np.ndarray | None = None) -> tuple[int, float]:
    """Closest IJG quality for 8x8 tables in natural order, and the mean error.

    An error of 0 means the tables are exactly libjpeg's at that quality.
    """
    luma = np.asarray(luma, np.float64).reshape(8, 8)
    best, best_err = 0, np.inf
    for q in range(1, 101):
        t = get_tables(q)
        err = np.abs(t[:, :, 0] - luma).mean()
        if chroma is not None:
            err = (err + np.abs(t[:, :, 1] - np.asarray(chroma, np.float64).reshape(8, 8)).mean()) / 2
        if err < best_err:
            best, best_err = q, err
    return best, float(best_err)


def file_tables(path: str) -> dict[int, np.ndarray] | None:
    """Quantization tables of a JPEG file (natural order), or None."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            if im.format not in ("JPEG", "MPO"):  # MPO: camera JPEG with a preview
                return None
            return {k: np.asarray(v, np.int32).reshape(8, 8) for k, v in im.quantization.items()}
    except Exception:  # noqa: BLE001, unreadable or not an image
        return None


def dip_ratio(curve: np.ndarray, i: int, width: int = 2) -> float:
    """Depth of a local minimum at ``i``: the lower of the highest values within
    ``width`` steps on each side, over the value at ``i``. 0 if not a minimum.

    Looking two steps out matters: at low qualities neighbouring tables are so
    close that the dip spans two qualities.
    """
    lo, hi = max(i - width, 0), min(i + width, len(curve) - 1)
    if i == 0 or i == len(curve) - 1 or curve[i] > curve[lo:hi + 1].min():
        return 0.0
    left, right = curve[lo:i].max(), curve[i + 1 : hi + 1].max()
    return float(min(left, right) / max(curve[i], 1e-9))


def quality_from_pixels(image: np.ndarray) -> tuple[int | None, float]:
    """Quality with the sharpest dip in the recompression curve, and the dip ratio.

    The ratio is (smaller neighbour) / (value at the dip); values below 1.3
    (2.0 above quality 95) mean no clear dip, i.e. probably never JPEG
    compressed (quality None).
    """
    c = loss_curve(image, normalize=False)  # c[i] belongs to quality i + 1
    best, best_ratio = None, 1.0
    for i in range(1, 99):
        ratio = dip_ratio(c, i)
        if ratio > best_ratio:
            best, best_ratio = i + 1, ratio
    # above 95 the tables of neighbouring qualities barely differ and natural
    # images show shallow dips there, so demand a deeper one
    if best_ratio < 1.3 or (best is not None and best > 95 and best_ratio < 2.0):
        return None, float(best_ratio)
    return best, float(best_ratio)


def estimate_qf(image, path: str | None = None) -> int:
    """Best guess of the last JPEG quality, or 101 when there is no sign of JPEG.

    101 follows Noiseprint's convention for uncompressed images; Noiseprint
    picks its network by this number. ``ijg_quality_from_tables`` and
    ``quality_from_pixels`` give the estimates with their evidence.
    """
    if path:
        tables = file_tables(path)
        if tables:
            q, _ = ijg_quality_from_tables(tables[0], tables.get(1))
            return q
    q, _ = quality_from_pixels(image)
    return 101 if q is None else q
