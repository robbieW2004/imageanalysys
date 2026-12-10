import sys, time; S=sys.argv[1]
import numpy as np, cv2 as cv, skimage.data as sd
from gui.sherloq_app.core import stego_jpeg as J
from gui.sherloq_app.core.jpeg import get_tables
rng = np.random.default_rng(0)
big = cv.imread(S + "/big12mp.jpg")
src = cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
C = cv.dct(np.eye(8), flags=cv.DCT_ROWS).T
def lj(img, q, gray=False):
    if gray: img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], -1)
def decode(coef, shape, table):
    d = np.einsum("ux,buv,vy->bxy", C, coef * table, C) + 128
    h, w = shape
    return np.clip(np.rint(d), 0, 255).astype(np.uint8).reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
for q in (50, 75, 90, 95):
    for gray in (True, False):
        im = lj(src, q, gray); t = get_tables(q)[:, :, 0]
        r = J.analyse(im, t)
        print(f"cover q{q} {'gray' if gray else 'color'}: err {r.error:.3f} jsteg p {r.jsteg_p:.2f} ext {r.jsteg_extent:.2f} beta {r.beta:.3f} {np.round(r.betas,3).tolist()}")
for q in (75, 90):
    im = lj(src, q, True); t = get_tables(q)[:, :, 0]
    coef, err = J.coefficients(im.astype(np.float32), t)
    h, w = im.shape[0] // 8 * 8, im.shape[1] // 8 * 8
    # JSteg: sequential LSB replacement on AC coefficients not in {0, 1}
    for frac in (0.1, 0.5, 1.0):
        c = coef.copy().reshape(len(coef), 64)
        ac = c[:, 1:]
        nb = int(frac * len(c))
        part = ac[:nb]
        m = (part != 0) & (part != 1)
        bits = rng.integers(0, 2, m.sum())
        vals = part[m]
        part[m] = (vals & ~1) | bits
        ac[:nb] = part
        st = decode(c.reshape(-1, 8, 8), (h, w), t)
        r = J.analyse(st, t)
        print(f"jsteg q{q} {frac}: p {r.jsteg_p:.2f} ext {r.jsteg_extent:.2f} beta {r.beta:.3f}")
    for beta in (0.05, 0.1, 0.2, 0.4):
        c = coef.copy().reshape(len(coef), 64)
        ac = c[:, 1:]
        m = (ac != 0) & (rng.random(ac.shape) < beta)
        ac[m] -= np.sign(ac[m])
        st = decode(c.reshape(-1, 8, 8), (h, w), t)
        r = J.analyse(st, t)
        print(f"f5 q{q} beta {beta}: est {r.beta:.3f} {np.round(r.betas,3).tolist()} jsteg p {r.jsteg_p:.2f} err {r.error:.3f}")
im = lj(src, 75); t0 = time.time(); r = J.analyse(lj(cv.resize(big, None, fx=2, fy=2), 85), get_tables(85)[:, :, 0]); print("48MP", time.time() - t0, r.error, r.beta)
r = J.analyse(src, None); print("png", r.quality_note, r.error, r.error_off, r.reliable)
