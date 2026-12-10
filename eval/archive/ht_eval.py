import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ht_sim import halftone, colour_halftone, scan
from gui.sherloq_app.core import halftone as HT
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
N = int(sys.argv[2]); MODE = sys.argv[3]; Q = int(sys.argv[4])
def load(f, size=900):
    img = cv.imread(f); s = size / max(img.shape[:2])
    return cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
def overlap(res, box, which):
    x, y, w, h = box
    m = res.mask(which)
    return m[y:y+h, x:x+w].mean() > 0.3
t = time.time()
stats = {k: [0, 0, 0] for k in ("clean", "digital", "foreign", "blur")}
nat = 0
for i in range(N):
    rng = np.random.default_rng(i)
    src = load(files[(i * 3) % len(files)])
    other = load(files[(i * 3 + 1) % len(files)])
    period = rng.uniform(4.5, 8); ang = rng.choice([45, 15, 0, 75])
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32)
    def pr(img_bgr, per, a):
        if MODE == "colour":
            return colour_halftone(img_bgr, per)
        return halftone(cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY).astype(np.float32), per, a)
    printed = pr(src, period, ang)
    H, W = printed.shape[:2]
    other = cv.resize(other, (W, H), interpolation=cv.INTER_AREA)
    bw, bh = 160, 160
    x, y = int(rng.integers(50, W - bw - 50)), int(rng.integers(50, H - bh - 50))
    box = (x, y, bw, bh)
    variants = {"clean": printed}
    oth = other if MODE == "colour" else cv.cvtColor(other, cv.COLOR_BGR2GRAY)
    d = printed.copy(); d[y:y+bh, x:x+bw] = oth[y:y+bh, x:x+bw] * 0.9 + 15; variants["digital"] = d
    o2 = pr(other, period * 1.3, (ang + 30) % 90)
    f = printed.copy(); f[y:y+bh, x:x+bw] = o2[y:y+bh, x:x+bw]; variants["foreign"] = f
    b = printed.copy(); b[y:y+bh, x:x+bw] = cv.GaussianBlur(printed, (0, 0), period / 2)[y:y+bh, x:x+bw]; variants["blur"] = b
    for k, img in variants.items():
        r = HT.analyse(scan(img, seed=i, q=Q))
        st = stats[k]
        st[0] += r.found
        if k == "clean":
            st[1] += bool(r.missing.any() or r.foreign.any()); st[2] += int(r.missing.sum() + r.foreign.sum())
        else:
            hit = overlap(r, box, "missing") or overlap(r, box, "foreign")
            st[1] += hit
            outside = r.mask("missing") | r.mask("foreign"); outside[max(0,y-64):y+bh+64, max(0,x-64):x+bw+64] = False
            st[2] += bool(outside.any())
    nr = HT.analyse(cv.imdecode(cv.imencode(".jpg", src, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1))
    nat += nr.found
for k, (fnd, hit, extra) in stats.items():
    print(f"{k}: screen found {fnd}/{N}; " + (f"pages with a false mark {hit}, false blocks {extra}" if k == "clean" else f"region found {hit}/{N}, pages with marks elsewhere {extra}"))
print(f"natural photos: screen 'found' in {nat}/{N}; {time.time()-t:.0f}s")
