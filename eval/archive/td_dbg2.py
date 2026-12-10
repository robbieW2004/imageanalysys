import sys, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from td_gen import *
from gui.sherloq_app.core import trackdots as T
from scipy.spatial import cKDTree
rng = np.random.default_rng(0)
g = docucolor_grid(5, 10, 3, 4, 2015, [1, 2, 3])
img = scan(page(rng, grid=g), rng)
pts, _ = T.find_dots(img, 600)
print(len(pts), "expected pitch", 600 / 25.4)
tree = cKDTree(pts); dist, idx = tree.query(pts, k=9)
print("nn median", np.median(dist[:, 1]), np.percentile(dist[:, 1], [10, 50, 90]))
disp = (pts[idx[:, 1:]] - pts[:, None]).reshape(-1, 2)
for v, c in T._modes(disp, max(1.0, np.median(dist[:, 1]) * 0.2))[:8]: print(np.round(v, 1), c)
print(T.fit_lattice(pts) is None)
v1, v2, o, ij, ok = T.fit_lattice(pts)
print("v1", v1, "v2", v2, "on", ok.mean(), ok.sum())
r = T.analyse(img, 600); print(r.found, r.notes, None if r.tile is None else r.tile.shape)
