import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ht_sim import halftone, scan
from gui.sherloq_app.core import halftone as HT
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def load(f, size=900):
    img = cv.imread(f); s = size / max(img.shape[:2]); return cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
    rng = np.random.default_rng(i)
    src = load(files[(i * 3) % len(files)]); other = load(files[(i * 3 + 1) % len(files)])
    period = rng.uniform(4.5, 8); ang = rng.choice([45, 15, 0, 75])
    printed = halftone(cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32), period, ang)
    H, W = printed.shape; other = cv.resize(other, (W, H), interpolation=cv.INTER_AREA)
    bw = bh = 160
    x, y = int(rng.integers(50, W - bw - 50)), int(rng.integers(50, H - bh - 50))
    o2 = halftone(cv.cvtColor(other, cv.COLOR_BGR2GRAY).astype(np.float32), period * 1.3, (ang + 30) % 90)
    f = printed.copy(); f[y:y+bh, x:x+bw] = o2[y:y+bh, x:x+bw]
    r = HT.analyse(scan(f, seed=i))
    # blocks fully inside the box
    by0, by1 = -(-y // HT.STEP), (y + bh - HT.BLOCK) // HT.STEP
    bx0, bx1 = -(-x // HT.STEP), (x + bw - HT.BLOCK) // HT.STEP
    sl = (slice(by0, by1 + 1), slice(bx0, bx1 + 1))
    resid = (r.strength - r.expected)[sl]
    print(i, f"cover {r.cover[sl].round(2).ravel()[:6]}", "resid", resid.round(1).ravel()[:6], "strength", r.strength[sl].round(1).ravel()[:6], "miss", int(r.missing[sl].sum()), "for", int(r.foreign[sl].sum()), "inner blocks", resid.size)
