import sys, glob, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from pal_gen import *
from gui.sherloq_app.core import stego_lsb as L
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def planes(idx, pal):
    n = len(pal); order = np.argsort(lum(pal), kind="stable"); rank = np.empty(n, int); rank[order] = np.arange(n)
    return rank[idx].astype(np.uint8), idx.astype(np.uint8)
res = {}
for i, f in enumerate(files[:12]):
    rng = np.random.default_rng(i)
    rgb = np.asarray(Image.open(f).convert("RGB").reduce(4))
    for how in ("adaptive", "maxcov", "octree", "web"):
        for dither in (True, False):
            idx, pal = parts(roundtrip(quantize(rgb, how, dither=dither), "PNG"))
            for rate in (0, 0.1, 0.25, 0.5, 1.0):
                x = idx if rate == 0 else ezstego(idx, pal, rate, rng)
                rk, raw = planes(x, pal)
                res.setdefault((how, dither, rate), []).append((L.spa(rk), L.rs(rk), L.spa(raw)))
for k, v in res.items():
    v = np.array(v); print(k, "spa rank", np.round(np.median(v[:, 0]), 2), np.round(v[:, 0].max(), 2), np.round(v[:, 0].min(), 2), " rs rank med", np.round(np.median(v[:, 1]), 2), " spa raw med", np.round(np.median(v[:, 2]), 2))
