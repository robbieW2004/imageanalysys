import cv2 as cv
import numpy as np

from gui.sherloq_app.core import textlines as TL

WORDS = "invoice total amount due date account payment reference order price tax balance".split()


def _page(seed=0, forge=None, kind=None, amount=0.0, h=800, w=900, up=4):
    """A scanned looking page rendered at 4x and reduced; word `forge` can be
    moved down (kind 'shift', px), rotated ('tilt', degrees) or printed darker
    ('dark', grey levels)."""
    rng = np.random.default_rng(seed)
    img = np.full((h * up, w * up), 245, np.uint8)
    items = []
    y = 70 * up
    while y < (h - 50) * up:
        x = 60 * up
        while True:
            t = rng.choice(WORDS) if rng.random() < 0.6 else f"{rng.integers(10, 99999)}"
            (tw, th), _ = cv.getTextSize(t, cv.FONT_HERSHEY_SIMPLEX, 0.9 * up, up)
            if x + tw > (w - 60) * up:
                break
            items.append((t, x, y, tw, th))
            x += tw + int(rng.integers(14, 22)) * up
        y += 48 * up
    for i, (t, x, y, tw, th) in enumerate(items):
        if i == forge:
            pad = th
            layer = np.full((3 * th + pad, tw + 2 * pad), 255, np.uint8)
            ink = 0 if kind == "dark" else 30
            cv.putText(layer, t, (pad, pad + th), cv.FONT_HERSHEY_SIMPLEX, 0.9 * up, ink, up, cv.LINE_AA)
            if kind == "tilt":
                rot = cv.getRotationMatrix2D((pad, pad + th), amount, 1.0)
                layer = cv.warpAffine(layer, rot, layer.shape[::-1], borderValue=255)
            dy = int(round(amount * up)) if kind == "shift" else 0
            y0, x0 = y - pad - th + dy, x - pad
            region = img[y0 : y0 + layer.shape[0], x0 : x0 + layer.shape[1]]
            np.minimum(region, (layer.astype(np.float32) * 245 / 255).astype(np.uint8), out=region)
        else:
            cv.putText(img, t, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.9 * up, 30, up, cv.LINE_AA)
    img = cv.resize(img, (w, h), interpolation=cv.INTER_AREA).astype(np.float32)
    img = cv.GaussianBlur(img, (0, 0), 0.8) + np.random.default_rng(seed + 9).normal(0, 2.5, (h, w))
    box = None
    if forge is not None:
        t, x, y, tw, th = items[forge]
        box = (x // up, (y - th) // up, tw // up, th // up)
    return cv.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR), box


def _hits(res, box):
    x, y, w, h = box
    out = []
    for i in res.flagged:
        bx, by, bw, bh = res.words[i].box
        if bx < x + w + 2 and x < bx + bw + 2 and by < y + h + 4 and y < by + bh + 4:
            out.append(i)
    return out


def test_genuine_page_has_no_flags():
    for seed in range(3):
        res = TL.analyse(_page(seed)[0])
        assert len(res.lines) >= 12
        assert len(res.words) >= 60
        assert res.flagged == []
        assert res.scale["baseline"] < 0.3


def test_changed_words_are_found():
    for kind, amount in (("shift", 1.5), ("tilt", 2.0), ("dark", 0)):
        img, box = _page(4, forge=17, kind=kind, amount=amount)
        res = TL.analyse(img)
        hits = _hits(res, box)
        assert hits, kind
        assert len(res.flagged) == len(hits), kind  # nothing else
        reasons = " ".join(res.words[hits[0]].reasons())
        assert {"shift": "below the baseline", "tilt": "tilted", "dark": "darker"}[kind] in reasons


def test_texture_is_not_text():
    rng = np.random.default_rng(1)
    noise = cv.GaussianBlur(rng.normal(128, 60, (600, 800)).astype(np.float32), (0, 0), 3)
    img = np.clip((noise - 128) * 4 + 128, 0, 255).astype(np.uint8)
    res = TL.analyse(cv.cvtColor(img, cv.COLOR_GRAY2BGR))
    assert res.flagged == []
    assert len(res.lines) <= 2


def test_baseline_fit_ignores_a_shifted_word():
    x = np.arange(60, dtype=float)
    y = 0.02 * x + 5 + np.random.default_rng(0).normal(0, 0.1, 60)
    y[50:] += 3  # last word moved down
    coef, w = TL._robust_fit(x - x.mean(), y, 2)
    assert np.all(w[50:] == 0)
    assert abs(np.polyval(coef, 0) - (0.02 * x.mean() + 5)) < 0.1
