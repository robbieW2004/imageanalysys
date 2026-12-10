import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import stego_pvd as P
exec(open(sys.argv[1] + "/pvd_eval.py").read().split("rng =")[0].replace("S = sys.argv[1]; mode = sys.argv[2]; N = int(sys.argv[3])", "S = sys.argv[1]"))
for i, c in ((15, "R"), (57, "B"), (69, "R")):
    img = load(i); pl = P.channels_of(img)
    for order in ("rows", "columns"):
        ha, hs, hv = P.histograms(pl[c], order)
        n = lambda h: np.round(h[:12] * ha.sum() / h.sum()).astype(int)
        print(i, c, order, "a", ha[:12].astype(int)); print("      s", n(hs)); print("      v", n(hv))
        print("      fits narrow s", np.round(P.fit(ha, hs, "narrow"), 2), "v", np.round(P.fit(ha, hv, "narrow"), 2))
