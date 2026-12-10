import cv2 as cv, numpy as np
rng = np.random.default_rng(0)
a = rng.integers(0, 255, (64, 64, 3), np.uint8); b = cv.GaussianBlur(a, (3, 3), 0)
args = ([0, 1, 2], None, [256, 256, 256], [0, 256] * 3)
h1, h2 = cv.calcHist([a], *args), cv.calcHist([b], *args)
for m in (cv.HISTCMP_CORREL, cv.HISTCMP_CHISQR, cv.HISTCMP_INTERSECT, cv.HISTCMP_BHATTACHARYYA):
    flat = cv.compareHist(h1.reshape(-1, 1), h2.reshape(-1, 1), m)
    try:
        nd = cv.compareHist(h1, h2, m)
    except cv.error:
        nd = "error"
    print(cv.__version__, m, nd, flat)
