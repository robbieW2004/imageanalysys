import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ip_fill import criminisi
from gui.sherloq_app.core import inpainting as IP
def zc(gray, oy, ox, S=2, R=3, tol=0.5):
    h, w = gray.shape
    gh, gw = oy.shape
    qy, qx = np.mgrid[0:gh, 0:gw] * S
    best = np.zeros((gh, gw), np.float32)
    pad = np.pad(gray, R + 1, mode="reflect")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy = np.roll(np.roll(oy, dy, 0), dx, 1); cx = np.roll(np.roll(ox, dy, 0), dx, 1)
            cnt = np.zeros((gh, gw), np.float32)
            for wy in range(-R, R + 1):
                for wx in range(-R, R + 1):
                    ay = np.clip(qy + wy, 0, h - 1); ax = np.clip(qx + wx, 0, w - 1)
                    by = np.clip(ay + cy, 0, h - 1); bx = np.clip(ax + cx, 0, w - 1)
                    cnt += np.abs(gray[ay, ax] - gray[by, bx]) <= tol
            best = np.maximum(best, cnt)
    return best / (2 * R + 1) ** 2
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for k in (4, 10, 22):
    img = cv.imread(files[k]); s = 1000 / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    H, W = img.shape[:2]; y, x, hh = H//2, W//2, 80
    hole = np.zeros((H, W), bool); hole[y:y+hh, x:x+hh] = True
    filled = criminisi(img, hole, 9, search=150)
    for q in (None, 90):
        im = filled if q is None else cv.imdecode(cv.imencode(".jpg", filled, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.float32)
        r = IP.analyse(im)
        sd = np.sqrt(np.maximum(cv.blur(g*g,(5,5)) - cv.blur(g,(5,5))**2, 0))[::2, ::2][:r.oy.shape[0], :r.oy.shape[1]]
        for tol in ((0.5, 2.5) if q is None else (2.5, 4.5)):
            z = zc(g, r.oy, r.ox, tol=tol)
            ins = z[y//2+3:(y+hh)//2-3, x//2+3:(x+hh)//2-3]; tex = sd >= 5
            out = z.copy(); out[y//2-4:(y+hh)//2+4, x//2-4:(x+hh)//2+4] = 0
            print(k, q, tol, "inside pct", np.round(np.percentile(ins, [10, 25, 50, 75]), 2), "outside textured pct", np.round(np.percentile(out[tex], [50, 99, 99.9]), 2))
