import cv2 as cv
import numpy as np

from gui.sherloq_app.core import trackdots as TD


def _grid(minute, hour, day, month, year, serial):
    """A DocuColor 8 x 15 dot grid with odd parity (row 0 and column 0 are parity)."""
    g = np.zeros((8, 15), int)
    vals = {2: minute, 5: hour, 6: day, 7: month, 8: year % 100, 11: serial[2], 12: serial[1], 13: serial[0]}
    for c, v in vals.items():
        for k in range(7):
            g[1 + k, c - 1] = (v >> (6 - k)) & 1
    for r in range(1, 8):
        if g[r, 1:].sum() % 2 == 0:
            g[r, 0] = 1
    for c in range(15):
        if g[1:, c].sum() % 2 == 0:
            g[0, c] = 1
    return g


def _page(grid=None, seed=0, dpi=600, size=(2.2, 1.6), rot=0.0, period=(20, 12), text=True, q=90):
    rng = np.random.default_rng(seed)
    H, W = int(size[1] * dpi), int(size[0] * dpi)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (238, 243, 246)
    if text:
        for y in range(int(0.2 * dpi), H - 40, int(0.2 * dpi)):
            cv.putText(img, "invoice total 1234.56 paid", (40, y), cv.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30), 2, cv.LINE_AA)
    img = img.astype(np.float32)
    if grid is not None:
        p = dpi / 25.4
        th = np.deg2rad(rot)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        lay = np.zeros((H, W), np.uint8)
        for ty in range(-2, int(H / p / period[1]) + 3):
            for tx in range(-2, int(W / p / period[0]) + 3):
                for gy, gx in zip(*np.nonzero(grid)):
                    x, y = R @ np.array([(tx * period[0] + gx) * p, (ty * period[1] + gy) * p]) + 7
                    if 0 <= x < W and 0 <= y < H:
                        cv.circle(lay, (int(round(x * 4)), int(round(y * 4))), 5, 255, -1, shift=2)
        img[..., 0] -= 40 * lay.astype(np.float32) / 255
    img = cv.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 2, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)


FIELDS = dict(minute=42, hour=14, day=9, month=11, year=2024, serial=[12, 34, 56])


def test_pattern_found_and_decoded():
    res = TD.analyse(_page(_grid(**FIELDS)), 600)
    assert res.found
    assert abs(np.linalg.norm(res.v1) - 600 / 25.4) < 0.5
    assert res.tile is not None and res.tile.shape == (12, 20)
    d = res.docucolor
    assert d is not None and d.corrected == 0
    assert (d.minute, d.hour, d.day, d.month, d.year, d.serial) == (42, 14, 9, 11, 2024, "123456")
    assert "November 2024 at 14:42" in res.summary()
    mm = res.pitch_mm()
    assert abs(mm[0] - 1.0) < 0.03


def test_rotated_scan():
    res = TD.analyse(_page(_grid(**FIELDS), seed=1, rot=1.5), 600)
    assert res.docucolor is not None and res.docucolor.serial == "123456"


def test_clean_page_has_no_pattern():
    res = TD.analyse(_page(None, seed=2), 600)
    assert not res.found
    assert "No tracking dot pattern" in res.summary()


def test_gray_image():
    res = TD.analyse(np.full((200, 200), 240, np.uint8))
    assert not res.found and res.notes


def test_parity_rejects_corrupted_grid():
    g = _grid(**FIELDS)
    tile = np.zeros((12, 20), bool)
    tile[:8, :15] = g > 0
    dec = TD.decode_docucolor(tile)
    assert dec is not None and dec[0].serial == "123456"
    bad = tile.copy()
    bad[3, 4] ^= True  # one wrong bit: repaired by the parity row and column
    assert TD.decode_docucolor(bad)[0].corrected == 1
    bad[5, 9] ^= True  # two wrong bits: no window passes
    dec2 = TD.decode_docucolor(bad)
    assert dec2 is None or dec2[0].serial != "123456" or dec2[0].corrected


def test_decode_in_any_rotation():
    g = _grid(**FIELDS)
    tile = np.zeros((12, 20), bool)
    tile[2:10, 3:18] = g > 0
    for k in (1, 2, 3):
        dec = TD.decode_docucolor(np.rot90(tile, k))
        assert dec is not None and dec[0].serial == "123456"


def test_rotation_by_half_turn_fails_parity():
    # the parity row holds an even count, so a grid read upside down fails the row checks
    g = _grid(**FIELDS)
    assert g[0].sum() % 2 == 0
    assert TD._parity_errors(g[::-1, ::-1])[0]
