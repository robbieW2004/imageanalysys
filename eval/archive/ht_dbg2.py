import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ht_sim import halftone, scan
from gui.sherloq_app.core import halftone as HT
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for i in range(12):
    rng = np.random.default_rng(i)
    src = cv.imread(files[i * 3]); s = 900 / max(src.shape[:2]); src = cv.resize(src, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    period = rng.uniform(4.5, 8); ang = rng.choice([45, 15, 0, 75])
    r = HT.analyse(scan(halftone(cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype(np.float32), period, ang), seed=i))
    nr = HT.analyse(cv.imdecode(cv.imencode(".jpg", src, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1))
    print(i, f"p {period:.1f} a {ang}", "missing", int(r.missing.sum()), "foreign", int(r.foreign.sum()), "| natural peaks", [(p.fy, p.fx, round(p.strength, 1)) for p in nr.peaks][:4])
