import sys, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from td_gen import *
from gui.sherloq_app.core import trackdots as T
rng = np.random.default_rng(0)
g = docucolor_grid(5, 10, 3, 4, 2015, [1, 2, 3])
for dots in (True, False):
    img = scan(page(rng, grid=g, dots=dots), rng)
    ev, paper = T.yellow_evidence(img, 2.4)
    v = ev[paper]; med = np.median(v); sd = 1.4826 * np.median(np.abs(v - med))
    print("dots", dots, "med", med, "sd", sd, "pct", np.percentile(v, [50, 99, 99.9, 99.99]).round(1), "max", v.max())
    sm = cv.GaussianBlur(ev, (0, 0), 1.2)
    print("  smoothed pct", np.percentile(sm[paper], [99, 99.9, 99.99]).round(1))
