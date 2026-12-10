import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import stego_pvd as P
exec(open(sys.argv[1] + "/pvd_eval.py").read().split("rng =")[0].replace("S = sys.argv[1]; mode = sys.argv[2]; N = int(sys.argv[3])", "S = sys.argv[1]"))
for i in (15, 57, 69, 82):
    img = load(i); print(i, img.shape)
    pl = P.channels_of(img); c = "R" if "R" in pl else "Gray"
    seq, cols = P.sequence(pl[c], "columns")
    ha, hr = P.histograms(seq, cols)
    hr2 = hr * ha.sum() / hr.sum()
    print("  bins0..9 aligned", ha[:10].astype(int)); print("  shifted        ", np.round(hr2[:10]).astype(int))
    # swapped roles: pairs starting at odd positions as 'embedding'
    s2, c2 = seq[1:], cols[1:]
    hb, hr3 = P.histograms(s2, c2)
    print("  fit narrow", np.round(P.fit(ha, hr, "narrow"), 2), "swapped", np.round(P.fit(hb, hr3, "narrow"), 2))
