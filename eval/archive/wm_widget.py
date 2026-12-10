import sys, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
from gui.sherloq_app.tools.stego import watermark as V
S = sys.argv[1]
img = cv.imread(S + "/wm_marked.png")
for name, x in (("full", img), ("crop", img[3:, 5:])):
    r = W.analyse(x)
    cv.imwrite(f"{S}/wmv_{name}_votes.png", V.vote_view(x, r)); cv.imwrite(f"{S}/wmv_{name}_scores.png", V.score_plot(r))
    cv.imwrite(f"{S}/wmv_{name}_bits.png", V.bits_view(r)); cv.imwrite(f"{S}/wmv_{name}_res.png", V.residue_view(r))
    print(name, r.summary()[:160])
