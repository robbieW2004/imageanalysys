import sys, glob, numpy as np
sys.path.insert(0, sys.argv[1])
from pal_gen import *
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
from scipy.stats import kendalltau
for f in files[:3]:
    rgb = np.asarray(Image.open(f).convert("RGB").reduce(4))
    for how in ("adaptive", "web", "median", "maxcov", "octree", "liq"):
        try:
            p = roundtrip(quantize(rgb, how), "PNG")
        except Exception as e:
            print(how, "fail", e); continue
        idx, pal = parts(p)
        used = np.bincount(idx.ravel(), minlength=256)
        nu = int((used > 0).sum())
        L = lum(pal)
        # adjacent colour distance vs random permutations
        u = np.flatnonzero(used)
        d = np.linalg.norm(np.diff(pal[u].astype(float), axis=0), axis=1).mean()
        rng = np.random.default_rng(0)
        rnd = [np.linalg.norm(np.diff(pal[rng.permutation(u)].astype(float), axis=0), axis=1).mean() for _ in range(200)]
        print(f"{how:9s} used {nu:3d} tau(freq) {kendalltau(np.arange(len(u)), -used[u])[0]:+.2f} tau(lum) {kendalltau(np.arange(len(u)), L[u])[0]:+.2f} adjdist {d:.0f} vs random {np.mean(rnd):.0f}+-{np.std(rnd):.0f}")
