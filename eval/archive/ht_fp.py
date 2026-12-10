import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ht_sim import halftone, scan
from gui.sherloq_app.core import halftone as HT
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
crops = []
for i in range(36):
    rng = np.random.default_rng(i)
    src = cv.imread(files[(i * 3) % len(files)]); s = 900 / max(src.shape[:2]); src = cv.resize(src, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    period = rng.uniform(4.5, 8); ang = rng.choice([45, 15, 0, 75])
    img = scan(halftone(cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32), period, ang), seed=i)
    r = HT.analyse(img)
    m = r.mask("missing") | r.mask("foreign")
    if m.any():
        ys, xs = np.nonzero(m)
        y0, x0 = ys.min(), xs.min()
        print(i, f"p {period:.1f} a {ang}", "miss", int(r.missing.sum()), "for", int(r.foreign.sum()), "at", (x0, y0), "cover", r.cover[r.missing | r.foreign].round(2), "resid", (r.strength - r.expected)[r.missing | r.foreign].round(1), "strength", r.strength[r.missing|r.foreign].round(1))
        crops.append(cv.resize(src[y0:y0+128, x0:x0+192], (192, 128)))
if crops: cv.imwrite(sys.argv[1] + "/ht_fp.png", np.hstack(crops))
