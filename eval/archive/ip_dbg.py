import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ip_fill import criminisi
from gui.sherloq_app.core import inpainting as IP
f = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))[4]
img = cv.imread(f); s = 1000 / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
H, W = img.shape[:2]; y, x, hh, ww = H//2, W//2, 80, 80
hole = np.zeros((H, W), bool); hole[y:y+hh, x:x+ww] = True
filled = criminisi(img, hole, 9, search=150)
r = IP.analyse(filled)
print(r.shape, r.scale, r.genuine)
print("ratio shape", r.ratio.shape, "marked shape", r.marked.shape)
sc = r.ratio.shape[0] / H
ys, xs = int(y*sc), int(x*sc); hs = int(hh*sc)
inside = r.ratio[ys:ys+hs, xs:xs+hs]
print("inside ratio pct", np.nanpercentile(inside, [5, 25, 50, 75]))
print("outside ratio pct", np.nanpercentile(r.ratio, [1, 5, 25, 50]))
print("marked inside", r.marked[ys:ys+hs, xs:xs+hs].mean(), "outside", r.marked.mean())
print("density inside max", r.density[ys:ys+hs, xs:xs+hs].max())
d = np.abs(filled.astype(int) - img.astype(int)).sum(2); print("changed px", (d > 0).sum())
