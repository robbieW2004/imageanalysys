import sys; S = sys.argv[1]; sys.path.insert(0, S)
import numpy as np, cv2 as cv, time
from dimple_lib import camera_jpeg
from gui.sherloq_app.core import dimples as D
big = cv.imread(S + "/big12mp.jpg")
src = cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
other = cv.resize(big, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
def rep(name, img, box=None):
    d = D.analyse(img)
    rel = d.relative
    msg = f"{name:30s} present={d.present} best={d.best} t={d.t[d.best]:.1f} ratio={d.ratio:.2f} amp={d.amplitude:.2f}"
    if d.present:
        good = np.isfinite(rel)
        if box is None:
            msg += f" rel p5/p50={np.nanpercentile(rel,5):.2f}/{np.nanmedian(rel):.2f} moved={d.moved.sum()}"
        else:
            y0, y1, x0, x1 = box
            full = D.expand(rel, img.shape[:2]); mv = D.expand(d.moved.astype(float), img.shape[:2])
            inside = np.zeros(img.shape[:2], bool); inside[y0:y1, x0:x1] = True
            sc = D.score_map(img)
            msg += f" score in={sc[inside].mean():.2f} out={sc[~inside].mean():.2f} out>0.65={np.mean(sc[~inside]>0.65):.3f} in>0.65={np.mean(sc[inside]>0.65):.3f}"
    print(msg)
rep("png", src)
for q in (75, 90, 98):
    rep(f"floor {q}", camera_jpeg(src, q, "dctfloor"))
cam = camera_jpeg(src, 90, "dctfloor")
box = (300, 556, 500, 820)
def save(img, q):
    if q is None: return img
    _, e = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q]); return cv.imdecode(e, 1)
for q in (None, 95, 85):
    a = cam.copy(); a[300:556, 500:820] = other[100:356, 100:420]; rep(f"paste png src, save {q}", save(a, q), box)
    a = cam.copy(); a[300:556, 500:820] = cv.GaussianBlur(cam[300:556, 500:820], (0, 0), 0.8); rep(f"blur region, save {q}", save(a, q), box)
    cam2 = camera_jpeg(other, 90, "dctceil")
    a = cam.copy(); a[300:556, 500:820] = cam2[103:359, 105:425]; rep(f"paste other camera shifted, {q}", save(a, q), box)
t0 = time.time(); D.analyse(cv.resize(big, None, fx=2, fy=2)); print("48MP-ish time", time.time() - t0)
