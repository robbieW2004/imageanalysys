import sys, glob, cv2 as cv, numpy as np
from ep_lib import *
files = sorted(glob.glob("cam/real/*.jpg"))
for f in files[::9]:
    img = cv.imread(f); g = gray(img)
    xs, ys, nx, ny = edges(g)
    P = profiles(g, xs, ys, nx, ny)
    ok, C, w, o, u, lo, hi = measure(P)
    print(f"{f.split('/')[-1][:24]:24s} {img.shape[1]}x{img.shape[0]} edges {len(xs)} ok {ok.sum()} width med {np.median(w[ok]):.2f} over {np.median(o[ok]):.3f} under {np.median(u[ok]):.3f}")
