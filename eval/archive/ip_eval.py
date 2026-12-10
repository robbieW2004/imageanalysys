import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ip_fill import criminisi
from gui.sherloq_app.core import inpainting as IP
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
N = int(sys.argv[2])
def load(f, size=1000):
    img = cv.imread(f); s = size / max(img.shape[:2]); return cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
def jpg(img, q):
    return img if q is None else cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
def hit(res, box):
    x, y, w, h = box
    for r in res.regions:
        rx, ry, rw, rh = r.box
        if rx < x + w and x < rx + rw and ry < y + h and y < ry + rh and r.kind == "inpainting":
            return True
    return False
t0 = time.time()
stats = {}
for i in range(N):
    rng = np.random.default_rng(i)
    img = load(files[(i * 3 + 1) % len(files)])
    H, W = img.shape[:2]
    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32)
    sd = np.sqrt(np.maximum(cv.blur(g * g, (61, 61)) - cv.blur(g, (61, 61)) ** 2, 0))
    for _ in range(50):
        hh, ww = int(rng.integers(50, 100)), int(rng.integers(50, 100))
        y, x = int(rng.integers(20, H - hh - 20)), int(rng.integers(20, W - ww - 20))
        if sd[y + hh // 2, x + ww // 2] > 15: break
    hole = np.zeros((H, W), bool); hole[y:y+hh, x:x+ww] = True
    filled = criminisi(img, hole, 9, search=150)
    for q in (None, 95, 85):
        clean = IP.analyse(jpg(img, q)); forged = IP.analyse(jpg(filled, q))
        st = stats.setdefault(q, [0, 0, 0, 0])
        st[0] += bool([r for r in clean.regions if r.kind == "inpainting"]); st[1] += len(clean.regions)
        st[2] += hit(forged, (x, y, ww, hh))
        st[3] += sum(1 for r in forged.regions if not (r.box[0] < x + ww and x < r.box[0] + r.box[2] and r.box[1] < y + hh and y < r.box[1] + r.box[3]))
        if i < 3: print(i, q, "clean", clean.summary()[-120:], "| forged", forged.summary()[-120:], [ (r.box, r.kind, round(r.coherence,2), round(r.median_ratio,2)) for r in forged.regions][:3])
for q, (fc, fr, h, other) in stats.items():
    print(f"q {q}: clean photos with an inpainting region {fc}/{N} (all regions {fr}); fill found {h}/{N}, other regions in forged {other}")
print(f"{time.time()-t0:.0f}s")
