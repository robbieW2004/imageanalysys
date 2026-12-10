import sys, time; S=sys.argv[1]
import numpy as np, cv2 as cv
from gui.sherloq_app.core import jpeg_grid as G
big = cv.imread(S + "/big12mp.jpg")
src = cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
other = cv.resize(big, None, fx=1/4, fy=1/4, interpolation=cv.INTER_AREA)
def lj(im, q): return cv.imdecode(cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
box = (296, 552, 496, 816)
def rep(name, im):
    t = time.time(); g = G.analyse(im); dt = time.time() - t
    msg = f"{name:34s} present={g.present} origin={g.origin} share={g.share:.2f} ({dt:.1f}s)"
    if g.present:
        sc = G.score_map(im)
        y0, y1, x0, x1 = box; inside = np.zeros(sc.shape, bool); inside[y0+32:y1-32, x0+32:x1-32] = True
        out = np.ones(sc.shape, bool); out[y0-64:y1+64, x0-64:x1+64] = False
        msg += f" score in={sc[inside].mean():.2f} out={sc[out].mean():.2f} out>0.5={np.mean(sc[out] > 0.5):.3f} foreign={(g.foreign >= 0).sum()}"
    print(msg)
rep("png (no jpeg)", src)
for q in (50, 75, 90, 95, 98):
    rep(f"jpeg q{q}", lj(src, q))
rep("jpeg q90 cropped 3,5", lj(src, 90)[3:, 5:])
rep("jpeg q90 resized 0.9", cv.resize(lj(src, 90), None, fx=0.9, fy=0.9))
cam = lj(src, 85); don = lj(other, 85)
y0, y1, x0, x1 = box
a = cam.copy(); a[y0:y1, x0:x1] = don[100+3:100+3+(y1-y0), 100+5:100+5+(x1-x0)]
rep("paste shifted jpeg, save png", a)
rep("paste shifted jpeg, save q95", lj(a, 95)); rep("paste shifted jpeg, save q85", lj(a, 85))
a = cam.copy(); a[y0:y1, x0:x1] = other[100:100+(y1-y0), 100:100+(x1-x0)]
rep("paste png region, save png", a); rep("paste png region, save q95", lj(a, 95))
a = cam.copy(); a[y0:y1, x0:x1] = cv.GaussianBlur(cam[y0:y1, x0:x1], (0, 0), 1)
rep("blurred region, save png", a)
t = time.time(); G.analyse(lj(big, 90)); print("12MP", time.time() - t)
