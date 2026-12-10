import sys, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from td_gen import *
from gui.sherloq_app.core import trackdots as T
for i in range(3):
    rng = np.random.default_rng(i)
    fields = dict(minute=int(rng.integers(0, 60)), hour=int(rng.integers(0, 24)), day=int(rng.integers(1, 29)), month=int(rng.integers(1, 13)), year=2000 + int(rng.integers(5, 30)), serial=[int(x) for x in rng.integers(0, 100, 3)])
    g = docucolor_grid(**fields)
    img = scan(page(rng, grid=g, dpi=600), rng)
    r = T.analyse(img, 600)
    full = np.zeros((12, 20), int); full[:8, :15] = g
    t = r.tile.astype(int)
    best = min(((np.abs(np.roll(np.roll(t, dy, 0), dx, 1) - full).sum(), dy, dx) for dy in range(t.shape[0]) for dx in range(t.shape[1])))
    print(i, "tile", t.shape, "errors vs truth", best, "decoded", r.docucolor is not None)
    if best[0]:
        tt = np.roll(np.roll(t, best[1], 0), best[2], 1)
        sup = np.roll(np.roll(r.support, best[1], 0), best[2], 1)
        for y, x in zip(*np.nonzero(tt != full)): print("   cell", y, x, "truth", full[y, x], "support", round(sup[y, x], 2))
