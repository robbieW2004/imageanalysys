"""Hidden Codes: QR codes and barcodes in bit planes, alpha, palette parity."""

import cv2 as cv
import numpy as np
from PIL import Image

from gui.sherloq_app.core import hidden_codes as H

ENC = cv.QRCodeEncoder.create()


def _photo(seed=0, shape=(384, 512)):
    rng = np.random.default_rng(seed)
    base = cv.GaussianBlur(rng.random((shape[0] // 8, shape[1] // 8, 3)).astype(np.float32), (0, 0), 1.5)
    img = cv.resize(base, shape[::-1], interpolation=cv.INTER_CUBIC) * 200 + 25
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _qr(text, module=3):
    return cv.resize(ENC.encode(text), None, fx=module, fy=module, interpolation=cv.INTER_NEAREST) > 0


# EAN-13, written from the standard's L, G and R digit patterns
_L = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
_G = ["".join("1" if c == "0" else "0" for c in p[::-1]) for p in _L]
_R = ["".join("1" if c == "0" else "0" for c in p) for p in _L]
_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def _ean13(digits12: str, module=3, height=90) -> np.ndarray:
    d = [int(c) for c in digits12]
    check = (10 - sum(x * (3 if i % 2 else 1) for i, x in enumerate(d)) % 10) % 10
    d.append(check)
    bits = "101"
    for i, x in enumerate(d[1:7]):
        bits += (_L if _PARITY[d[0]][i] == "L" else _G)[x]
    bits += "01010" + "".join(_R[x] for x in d[7:]) + "101"
    quiet = "0" * 11
    row = np.array([c == "1" for c in quiet + bits + quiet])  # True = bar (dark)
    return np.repeat(np.repeat(row[None], height, 0), module, 1), "".join(map(str, d))


def _put_lsb(img, mask, y, x, ch, dark_is_one=False, bit=0):
    out = img.copy()
    h, w = mask.shape
    val = (~mask if dark_is_one else mask) if mask.dtype == bool else mask
    region = out[y : y + h, x : x + w, ch]
    region &= np.uint8(255 ^ (1 << bit))
    region |= (val.astype(np.uint8) << bit)
    return out


def test_qr_in_lsb_and_inverted_and_bit2_are_found_and_hidden():
    img = _photo(1)
    assert not H.search(img).codes
    q = _qr("secret in red lsb")
    r = H.search(_put_lsb(img, q, 40, 60, 2))
    assert [c.text for c in r.hidden] == ["secret in red lsb"] and r.hidden[0].view.startswith("Red bit plane 0")
    x0, y0, x1, y1 = r.hidden[0].box
    assert abs(x0 - 60) < 20 and abs(y0 - 40) < 20
    r = H.search(_put_lsb(img, q, 40, 60, 0, dark_is_one=True))
    assert r.hidden and "inverted" in r.hidden[0].view
    r = H.search(_put_lsb(img, _qr("third plane"), 100, 200, 1, bit=2))
    assert r.hidden and r.hidden[0].view.startswith("Green bit plane 2")


def test_qr_in_alpha_and_palette_parity():
    img = _photo(2)
    q = _qr("alpha note")
    a = np.full(img.shape[:2], 255, np.uint8)
    a[30 : 30 + q.shape[0], 30 : 30 + q.shape[1]] -= (~q).astype(np.uint8)  # 254 where dark: invisible
    r = H.search(np.dstack([img, a]))
    assert r.hidden and r.hidden[0].text == "alpha note" and r.hidden[0].view.startswith("Alpha")
    pal = Image.fromarray(img[:, :, ::-1]).quantize(64)
    idx = np.asarray(pal).copy()
    p = _qr("palette parity")
    region = idx[20 : 20 + p.shape[0], 20 : 20 + p.shape[1]]
    region[:] = (region & 0xFE) | p.astype(np.uint8)
    r = H.search(img, idx)
    assert any(c.text == "palette parity" and "Palette" in c.view for c in r.hidden)


def test_barcode_in_lsb_and_visible_qr_is_not_hidden():
    img = _photo(3)
    bars, digits = _ean13("590123412345")
    r = H.search(_put_lsb(img, ~bars, 120, 80, 0))  # bars dark = 0
    assert any(c.text == digits and c.hidden and "EAN" in c.kind for c in r.codes), r.summary_lines()
    vis = img.copy()
    q = _qr("visible code", 4)
    vis[50 : 50 + q.shape[0], 50 : 50 + q.shape[1]] = (q * 255).astype(np.uint8)[:, :, None]
    r = H.search(vis)
    assert r.codes and not r.hidden and r.codes[0].text == "visible code"
    assert "visible in Image" in r.summary_lines()[0]


def test_one_pixel_module_qr_found_through_finder_patterns():
    img = _photo(4)
    q = _qr("tiny modules", 1)
    r = H.search(_put_lsb(img, q, 77, 133, 1))
    assert [c.text for c in r.hidden] == ["tiny modules"]
    x0, y0, x1, y1 = r.hidden[0].box
    assert abs(x0 - 133) < 8 and abs(y0 - 77) < 8
    noise = ((np.random.default_rng(0).random((400, 400)) > 0.5) * 255).astype(np.uint8)
    assert H.small_module_regions(noise) == []
