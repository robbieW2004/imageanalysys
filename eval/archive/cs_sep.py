import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from cs_gen import load, save
from gui.sherloq_app.core import chroma as C
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def seps(x):
    cb, cr, clip = C.ycc(x); w = (~clip).astype(np.float32)
    w[:12] = w[-12:] = 0; w[:, :12] = w[:, -12:] = 0
    out = []
    for vert in (None, "fancy"):
        E = []
        for ph in C._phases(vert):
            e = C.residual(cb, "fancy", vert, ph) ** 2 + C.residual(cr, "fancy", vert, ph) ** 2
            s, n = C._block_mean(e, w, 16); E.append(s / np.maximum(n, 1) / 2)
        E = np.stack(E); n = C._block_mean(w, np.ones_like(w), 16)[0] > 128
        mx = E.max(0)
        sel = n & (mx >= np.percentile(mx[n], 95))
        tot = E[:, sel].sum(1); k = tot.argmin()
        out.append(round(float(np.sqrt(tot[k] / np.delete(tot, k).mean())), 2))
        out.append(round(float(np.sqrt(np.percentile(mx[sel], 50))), 2))
    return out
res = {}
for i in range(12):
    img = load(files[(i * 5) % len(files)], np.random.default_rng(i))
    for tag, im in (("orig", img), ("x0.5", cv.resize(img, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)), ("x0.8", cv.resize(img, None, fx=0.8, fy=0.8, interpolation=cv.INTER_AREA)), ("x1.3", cv.resize(img, None, fx=1.3, fy=1.3, interpolation=cv.INTER_CUBIC))):
        for mode in ("png", 98, 95):
            x = (save(im, "png") if mode == "png" else save(im, "jpg", mode))[..., ::-1].copy()
            res.setdefault((tag, mode), []).append(seps(x))
for k, v in res.items():
    v = np.array(v); print(k, "h sep", v[:, 0], "\n        v sep", v[:, 2], "\n        detail", v[:, 3])
