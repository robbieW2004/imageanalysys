import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ht_sim import halftone, scan
from gui.sherloq_app.core import halftone as HT
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for i in range(4):
    rng = np.random.default_rng(i)
    src = cv.imread(files[i * 3]); s = 900 / max(src.shape[:2]); src = cv.resize(src, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    period = rng.uniform(4.5, 8); ang = rng.choice([45, 15, 0, 75])
    r = HT.analyse(scan(halftone(cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32), period, ang), seed=i))
    v = (r.cover >= HT.MIN_COVER) & (r.cover <= HT.MAX_COVER)
    resid = r.strength - r.expected
    print(f"period {period:.2f} ang {ang}: peaks {[(p.fy, p.fx, round(p.strength,1), round(p.period,2), round(p.angle,1)) for p in r.peaks]}")
    print("   missing", int(r.missing.sum()), "foreign", int(r.foreign.sum()), "valid", int(v.sum()), "resid pct", np.percentile(resid[v], [1, 5, 50]).round(1), "strength pct", np.percentile(r.strength[v], [5, 50, 95]).round(1))
    for c in np.linspace(0.15, 0.85, 8):
        sel = v & (abs(r.cover - c) < 0.05)
        if sel.sum(): print(f"     cover {c:.2f}: n {sel.sum()} strength med {np.median(r.strength[sel]):.1f} p5 {np.percentile(r.strength[sel],5):.1f}")
