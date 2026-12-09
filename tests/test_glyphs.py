import cv2 as cv
import numpy as np

from gui.sherloq_app.core import glyphs as GL


def _page(seed=0, noise=3.0, h=700, w=900):
    """A scanned looking page: lines of words and numbers, rendered at 2x and
    reduced (sub pixel variety), blurred and noisy."""
    rng = np.random.default_rng(seed)
    up = 2
    img = np.full((h * up, w * up), 245, np.uint8)
    words = "invoice total amount due date account payment reference order price tax balance".split()
    y = 80 * up
    while y < (h - 60) * up:
        x = 60 * up + int(rng.integers(0, 20))
        while x < (w - 260) * up:
            t = rng.choice(words) if rng.random() < 0.6 else f"{rng.integers(10, 99999)}.{rng.integers(0, 99):02d}"
            cv.putText(img, t, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.9 * up, 30, up, cv.LINE_AA)
            (tw, _), _ = cv.getTextSize(t, cv.FONT_HERSHEY_SIMPLEX, 0.9 * up, up)
            x += tw + int(rng.integers(20, 40)) * up // 2 + 1
        y += int(rng.integers(55, 70)) * up // 2 * 2
    img = cv.resize(img, (w, h), interpolation=cv.INTER_AREA).astype(np.float32)
    img = cv.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, noise, (h, w))
    return cv.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)


def _paste(img, res, rng):
    """Copy one character over another of the same size, return both boxes."""
    sizes = {}
    for i, g in enumerate(res.glyphs):
        sizes.setdefault(g.box[2:], []).append(i)
    group = max(sizes.values(), key=len)
    a, b = rng.choice(group, 2, replace=False)
    xa, ya, w, h = res.glyphs[a].box
    xb, yb = res.glyphs[b].box[:2]
    out = img.copy()
    out[yb - 1 : yb + h + 1, xb - 1 : xb + w + 1] = img[ya - 1 : ya + h + 1, xa - 1 : xa + w + 1]
    return out, res.glyphs[a].box, res.glyphs[b].box


def test_genuine_page_has_no_clones():
    for seed in range(3):
        res = GL.analyse(_page(seed))
        assert len(res.glyphs) > 120
        assert res.applicable
        assert res.clones == []


def test_pasted_character_is_found():
    rng = np.random.default_rng(5)
    found = 0
    for seed in range(3):
        img = _page(seed + 10)
        forged, src, dst = _paste(img, GL.analyse(img), rng)
        res = GL.analyse(forged)
        boxes = {frozenset((res.glyphs[c.a].box[:2], res.glyphs[c.b].box[:2])) for c in res.clones}
        found += frozenset((src[:2], dst[:2])) in boxes
        assert len(res.clones) <= 2  # the pair itself (and at most one neighbour fragment)
    assert found >= 2


def test_born_digital_page_is_not_applicable():
    clean = np.full((700, 900), 245, np.uint8)
    for k in range(12):
        cv.putText(clean, "12345 total 6789", (40, 50 + 50 * k), cv.FONT_HERSHEY_SIMPLEX, 0.9, 30, 2, cv.LINE_8)
    res = GL.analyse(cv.cvtColor(clean, cv.COLOR_GRAY2BGR))
    assert not res.applicable
    assert res.clones == []
    assert "too clean" in res.summary()


def test_blobs_and_bars_are_not_characters():
    img = np.full((300, 400), 240, np.uint8)
    cv.circle(img, (60, 60), 12, 40, -1)
    cv.rectangle(img, (150, 40), (300, 46), 40, -1)
    cv.rectangle(img, (100, 150), (106, 200), 40, -1)
    cv.putText(img, "K", (250, 200), cv.FONT_HERSHEY_SIMPLEX, 1.2, 40, 2)
    glyphs, _, _ = GL.find_glyphs(img.astype(np.float32))
    assert len(glyphs) == 1 and glyphs[0].box[0] > 240
