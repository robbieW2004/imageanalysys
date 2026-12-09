"""Donor search by local feature matching (core.provenance)."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import provenance as PV


def _photo(seed, size=(900, 1200)):
    """A textured synthetic photo: blobs, lines and text at random."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = cv.GaussianBlur(rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8), (0, 0), 1.5)
    img = cv.resize(img, (w, h), interpolation=cv.INTER_CUBIC)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        kind = rng.integers(3)
        if kind == 0:
            cv.circle(img, p, int(rng.integers(5, 40)), c, -1, cv.LINE_AA)
        elif kind == 1:
            q = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv.line(img, p, q, c, int(rng.integers(1, 5)), cv.LINE_AA)
        else:
            cv.putText(img, str(rng.integers(1000, 99999)), p, cv.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.6, 2)), c, 2, cv.LINE_AA)
    return img


def _folder(tmp_path, n=6):
    paths = []
    for k in range(n):
        p = tmp_path / f"cand_{k}.jpg"
        cv.imwrite(str(p), _photo(k), [cv.IMWRITE_JPEG_QUALITY, 92])
        paths.append(str(p))
    return paths


def _splice(donor, host, box, scale, angle, at):
    x, y, s = box
    patch = donor[y : y + s, x : x + s]
    M = cv.getRotationMatrix2D((s / 2, s / 2), angle, scale)
    n = int(s * scale)
    M[:, 2] += n / 2 - s / 2
    warped = cv.warpAffine(patch, M, (n, n))
    mask = cv.warpAffine(np.full((s, s), 255, np.uint8), M, (n, n)) > 128
    out = host.copy()
    region = out[at[1] : at[1] + n, at[0] : at[0] + n]
    region[mask] = warped[mask]
    out = cv.imdecode(cv.imencode(".jpg", out, [cv.IMWRITE_JPEG_QUALITY, 85])[1], cv.IMREAD_COLOR)
    return out, (at[0], at[1], n, n)


def test_spliced_region_is_traced_to_its_donor(tmp_path):
    paths = _folder(tmp_path)
    index = PV.index(paths, workers=2)
    assert len(index) == len(paths)
    donor = cv.imread(paths[3])
    comp, roi = _splice(donor, _photo(100), (500, 300, 260), 0.8, 15.0, (200, 250))
    found = PV.search(PV.extract(comp, roi), index)
    assert found and found[0].path == paths[3]
    best = found[0]
    assert best.inliers >= 20
    # the region was shrunk to 0.8 and turned by +15 degrees (counter-clockwise) before pasting
    assert abs(best.scale - 1 / 0.8) < 0.08
    assert abs(best.angle - 15.0) < 3.0
    outline = best.donor_outline(roi)
    centre = outline.mean(0)
    assert np.hypot(*(centre - [500 + 130, 300 + 130])) < 25
    assert len(found) == 1


def test_unrelated_region_finds_nothing(tmp_path):
    index = PV.index(_folder(tmp_path), workers=2)
    query = PV.extract(_photo(200), (300, 300, 300, 300))
    assert len(query.points) > 50
    assert PV.search(query, index) == []


def test_whole_image_copy_and_exclusion(tmp_path):
    paths = _folder(tmp_path, 4)
    index = PV.index(paths, workers=2)
    small = cv.resize(cv.imread(paths[1]), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    found = PV.search(PV.extract(small), index)
    assert found[0].path == paths[1]
    assert abs(found[0].scale - 2.0) < 0.1
    assert PV.search(PV.extract(small), index, exclude=paths[1]) == []


def test_reading_odd_paths_and_files(tmp_path):
    p = tmp_path / "fötø 写真.png"
    img = _photo(7, (200, 300))
    ok, data = cv.imencode(".png", img)
    p.write_bytes(data.tobytes())
    assert np.array_equal(PV.read(str(p)), img)
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    assert PV.read(str(tmp_path / "broken.jpg")) is None
    assert sorted(PV.list_images(str(tmp_path))) == sorted([str(p), str(tmp_path / "broken.jpg")])
    index = PV.index(PV.list_images(str(tmp_path)), workers=2)
    assert list(index) == [str(p)]
    flat = PV.extract(np.full((300, 300, 3), 128, np.uint8))
    assert len(flat.points) == 0 and PV.search(flat, index) == []
