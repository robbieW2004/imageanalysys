import sys, numpy as np, cv2 as cv
sys.path.insert(0, "."); sys.path.insert(0, "tests")
from test_glyphs import _page, _paste
from gui.sherloq_app.core import glyphs as GL
img = _page(11, h=900, w=1200)
forged, src, dst = _paste(img, GL.analyse(img), np.random.default_rng(3))
r = GL.analyse(forged)
boxes = [g.box for g in r.glyphs]
for b in (src, dst):
    m = [i for i, x in enumerate(boxes) if abs(x[0]-b[0]) <= 2 and abs(x[1]-b[1]) <= 2]
    print(b, m, [boxes[i] for i in m], [r.nearest[i]/r.genuine for i in m])
print(np.percentile(r.nearest[np.isfinite(r.nearest)], [1, 5, 50]))
g = r.glyphs
gray = cv.cvtColor(forged, cv.COLOR_BGR2GRAY).astype(np.float32)
u8 = np.clip(gray,0,255).astype(np.uint8)
ink = cv.adaptiveThreshold(u8, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 12) > 0
n, lab, st, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
x,y,w,h = dst
ks = set(lab[y:y+h, x:x+w].ravel()) - {0}
for k in ks:
    X,Y,W,H,A = st[k]
    mask=(lab[Y:Y+H,X:X+W]==k).astype(np.uint8)
    c,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    print(k, st[k], A/cv.contourArea(cv.convexHull(np.vstack(c))), gray[Y:Y+H,X:X+W].std())
print(forged[y-2:y+h+2, x-2:x+w+2, 0])
