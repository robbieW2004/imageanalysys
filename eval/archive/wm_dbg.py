import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for i in range(9):
    img = cv.imread(files[i]); size = [512, 768, 1024][i % 3]
    s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    y0, x0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2; img = img[y0:y0 + size, x0:x0 + size].copy()
    msg = [W.SDXL_BITS, W.SD1_BITS, list(np.random.default_rng(i).integers(0, 2, 32))][i % 3]
    m = W.embed(img, msg)
    v = W.block_votes(m)
    bits, agr = W.read_bits(v, len(msg))
    r = W.analyse(m)
    sc = r.scores
    print(i, len(msg), "found L", r.length, "score at true", round(sc[len(msg)], 1), "best", max(sc, key=sc.get), round(max(sc.values()), 1), "errors at true L", int((bits != np.array(msg)).sum()), "agree", round(float(agr.mean()), 2), r.known)
