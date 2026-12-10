import sys, numpy as np, cv2 as cv
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
from cfa_exp_lib import scene, capture
from gui.sherloq_app.core import cfa
mask = np.zeros((768, 1024), bool); mask[192:448, 320:640] = True
for name, code in [("EA", cv.COLOR_BayerBG2BGR_EA), ("VNG", cv.COLOR_BayerBG2BGR_VNG)]:
    a = capture(scene(1), code); d = cv.resize(cv.resize(capture(scene(2), code), (700, 525), interpolation=cv.INTER_AREA), (1024, 768))
    f = a.copy(); f[mask] = d[mask]
    for b in (8, 16, 32, 64):
        m = cfa.analyse(f, b); by, bx = slice(192 // b, 448 // b), slice(320 // b, 640 // b)
        inside = np.nanmean(m.prob[by, bx] > 0.5); out = m.prob.copy(); out[by, bx] = np.nan
        ma = cfa.analyse(a, b)
        print(name, b, f"inside {inside:.2f} outside {np.nanmean(out > 0.5):.2f} authentic-only false {np.nanmean(ma.prob > 0.5):.2f} strength {ma.strength:.2f}")
