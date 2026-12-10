import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for i in range(30):
    img = cv.imread(files[i % len(files)]); size = [512, 768, 1024][i % 3]
    s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    y0, x0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2; img = img[y0:y0 + size, x0:x0 + size].copy()
    c = W.analyse(img)
    if c.found:
        best = max(c.scores.items(), key=lambda kv: kv[1]); print(i, files[i], size, c.length, c.known, c.cropped, best, c.share)
        print(sorted(c.scores.items(), key=lambda kv: -kv[1])[:8])
