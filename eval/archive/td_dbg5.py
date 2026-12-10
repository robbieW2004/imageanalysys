import sys, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from td_gen import *
from gui.sherloq_app.core import trackdots as T
for rot in (0.7, 90.7, 180.4):
    for i in range(3):
        rng = np.random.default_rng(i)
        g = docucolor_grid(5, 10, 3, 4, 2015, [1, 2, 3])
        img = scan(page(rng, grid=g, rot=rot), rng)
        pts, disp, paper, sm, med, sd = T.find_dots(img, 600)
        fit = T.fit_lattice(pts)
        r = T.analyse(img, 600)
        print(rot, i, len(pts), "fit", None if fit is None else (np.round(fit[0], 2), np.round(fit[1], 2), round(float(fit[4].mean()), 2)), "found", r.found, "repeat", r.repeat, None if r.tile is None else r.tile.shape, r.docucolor is not None)
