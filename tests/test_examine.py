import json

import cv2 as cv
import numpy as np

from gui.sherloq_app import examine
from gui.sherloq_app.bench.forge import jpeg


def _photo(seed=0, shape=(256, 320)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 32, shape[1] // 32, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    return np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)


def test_double_jpeg_reported(tmp_path):
    p = str(tmp_path / "twice.jpg")
    cv.imwrite(p, jpeg(_photo(), 60), [cv.IMWRITE_JPEG_QUALITY, 90])
    r = examine.examine(p)
    assert r["double_compression"]["detected"]
    lo, hi = r["double_compression"]["quality_range"]
    assert lo - 2 <= 60 <= hi + 2
    text = examine.as_text(r)
    assert "Double compression: aligned" in text and "Processing history" in text


def test_png_and_unreadable(tmp_path, capsys):
    png = str(tmp_path / "a.png")
    cv.imwrite(png, _photo(1))
    bad = str(tmp_path / "b.jpg")
    with open(bad, "wb") as f:
        f.write(b"not an image")
    code = examine.main([png, bad, "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data[0]["size"]["width"] == 320 and "double_compression" not in data[0]
    assert data[1]["error"] == "unreadable image"
    assert code in (0, 2)


def test_html_report(tmp_path):
    p = str(tmp_path / "once.jpg")
    cv.imwrite(p, _photo(2), [cv.IMWRITE_JPEG_QUALITY, 85])
    out = str(tmp_path / "report.html")
    examine.main([p, "--html", out])
    with open(out, encoding="utf-8") as f:
        page = f.read()
    assert "once.jpg" in page and "<table" in page
