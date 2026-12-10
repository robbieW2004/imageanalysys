import sys, glob, cv2 as cv, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import jpeg_compat as JC
files = sorted(glob.glob("cam/real/*.jpg"))
img = cv.imread(files[int(sys.argv[1]) if len(sys.argv) > 1 else 0])
img = cv.resize(img, None, fx=0.4, fy=0.4, interpolation=cv.INTER_AREA)
for q in (95, 85, 75, 50):
    dec = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
    c = JC.analyse(dec)
    true = __import__("gui.sherloq_app.core.jpeg", fromlist=["x"]).get_tables(q)[:, :, 0]
    known = c.table > 0
    print(np.argwhere((c.table != true) & known)[:6].tolist(), c.table[(c.table != true) & known][:6], true[(c.table != true) & known][:6]); print(q, "hist", c.jpeg_history, "Q", c.quality, round(c.quality_error, 2), "steps right", (c.table[known] == true[known]).mean().round(2), "known", known.sum(), "noise", round(c.noise, 2), "rate", round(c.rate, 4), "incompat", c.incompatible.sum(), "/", c.tested.sum())
    ed = dec.copy(); h, w = ed.shape[:2]
    ed[h//3:h//3+100, w//3:w//3+100] = cv.GaussianBlur(ed, (0, 0), 1.0)[h//3:h//3+100, w//3:w//3+100]
    cv.putText(ed, "EDIT", (w//2, h//2), cv.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    c2 = JC.analyse(ed)
    m = JC.expand(c2.incompatible, ed.shape, c2.origin)
    gt = np.zeros(ed.shape[:2], bool); gt[h//3:h//3+100, w//3:w//3+100] = True
    print("   edited: incompat blocks", c2.incompatible.sum(), "blur box covered", m[gt].mean().round(2), "outside box & text", (m[~gt].sum()/64).round(0))
c = JC.analyse(img); print("never jpeg? (camera jpeg decoded, resized):", c.jpeg_history, c.summary()[:120])
