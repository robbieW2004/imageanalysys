import sys; S=sys.argv[1]
import numpy as np, cv2 as cv
big = cv.imread(S + "/big12mp.jpg")
src = cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
rng = np.random.default_rng(0)
def embed(x, p):
    m = rng.random(x.shape) < p
    y = x.copy(); y[m] = (y[m] & 0xFE) | rng.integers(0, 2, m.sum()).astype(np.uint8)
    return y
MASK = np.array([0, 1, 1, 0], bool)
def counts(g):
    """R and S shares for mask M and -M on groups of 4 horizontal pixels."""
    h, w = g.shape; w4 = w // 4 * 4
    G = g[:, :w4].reshape(-1, 4).astype(np.int16)
    f0 = np.abs(np.diff(G, axis=1)).sum(1)
    f1 = G.copy(); f1[:, MASK] ^= 1
    fn = G.copy(); fn[:, MASK] = ((fn[:, MASK] + 1) ^ 1) - 1
    a = np.abs(np.diff(f1, axis=1)).sum(1); b = np.abs(np.diff(fn, axis=1)).sum(1)
    n = len(G)
    return np.mean(a > f0), np.mean(a < f0), np.mean(b > f0), np.mean(b < f0)
def rs(g):
    r, s, rn, sn = counts(g)
    r1, s1, rn1, sn1 = counts(g ^ 1)
    d0, d1, dn0, dn1 = r - s, r1 - s1, rn - sn, rn1 - sn1
    a = 2 * (d1 + d0); b = dn0 - dn1 - d1 - 3 * d0; c = d0 - dn0
    disc = b * b - 4 * a * c
    if abs(a) < 1e-12: x = -c / b
    else:
        roots = [(-b + np.sqrt(max(disc, 0))) / (2 * a), (-b - np.sqrt(max(disc, 0))) / (2 * a)]
        x = min(roots, key=abs)
    return x / (x - 0.5)
for p in (0, 0.05, 0.1, 0.3, 0.6, 1.0):
    print(p, round(rs(embed(src[:, :, 1], p)), 3))
