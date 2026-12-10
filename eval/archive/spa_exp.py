import sys; S=sys.argv[1]
import numpy as np, cv2 as cv
big = cv.imread(S + "/big12mp.jpg")
src = cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
rng = np.random.default_rng(0)
def embed(x, p):
    m = rng.random(x.shape) < p
    y = x.copy(); y[m] = (y[m] & 0xFE) | rng.integers(0, 2, m.sum()).astype(np.uint8)
    return y
def spa(c):
    c = c.astype(np.int32)
    us = [c[:, :-1].ravel(), c[:-1, :].ravel()]; vs = [c[:, 1:].ravel(), c[1:, :].ravel()]
    u = np.concatenate(us); v = np.concatenate(vs)
    ve = v % 2 == 0
    x = np.sum((ve & (u < v)) | (~ve & (u > v)))
    y = np.sum((ve & (u > v)) | (~ve & (u < v)))
    k = np.sum((u >> 1) == (v >> 1))
    z = np.sum(u == v)
    P = u.size
    out = {}
    for name, a in (("a=k", k), ("a=2k", 2*k), ("a=.5(w+z)", 0.5*(k - z + z))):  # w = same pair differing; k includes z
        a = float(a); b = 2.0*(2*x - P); cc = float(y - x)
        d = b*b - 4*a*cc
        r = [(-b + np.sqrt(d))/(2*a), (-b - np.sqrt(d))/(2*a)]
        out[name] = round(min(r, key=abs), 3)
    # ker-style: alternative b = 2x - P
    return out
for p in (0, 0.05, 0.1, 0.3, 0.6, 1.0):
    s = embed(src[:, :, 1], p)
    print(p, spa(s))
