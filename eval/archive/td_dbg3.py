import sys, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from td_gen import *
from gui.sherloq_app.core import trackdots as T
g = docucolor_grid(5, 10, 3, 4, 2015, [1, 2, 3])
for dpi, yel, q in ((600, 40, 90), (600, 20, 90), (300, 40, 90), (300, 40, 75)):
    out = []
    for dots in (True, False):
        rng = np.random.default_rng(0)
        img = scan(page(rng, grid=g, dots=dots, dpi=dpi, yellow=yel), rng, q=q)
        dot_px = 0.1 / 25.4 * dpi
        ev, paper = T.yellow_evidence(img, max(dot_px, 1))
        sm = cv.GaussianBlur(ev, (0, 0), max(0.6, dot_px / 2))
        r = max(2, int(round(2 * dot_px)))
        pk = (sm == cv.dilate(sm, np.ones((2 * r + 1, 2 * r + 1), np.uint8))) & paper
        v = sm[paper]; med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med))
        out.append((dots, round(float(med), 2), round(float(mad), 2), np.percentile(sm[pk], [50, 90, 97, 99, 99.9]).round(1), int((sm[pk] > med + 3).sum())))
    print(dpi, yel, q, out)
