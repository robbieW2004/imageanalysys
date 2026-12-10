import sys, glob, numpy as np, cv2 as cv
from PIL import Image
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def up_matrix(n, kind, phase):
    m = (n + 1 + phase) // 2 + 1
    U = np.zeros((n, m))
    for i in range(n):
        j = i + phase
        k = j // 2
        if kind == "nearest":
            U[i, min(k, m - 1)] = 1
        elif kind == "fancy":
            nb = k - 1 if j % 2 == 0 else k + 1
            U[i, min(k, m - 1)] += 0.75; U[i, min(max(nb, 0), m - 1)] += 0.25
        elif kind == "linear":  # cosited
            if j % 2 == 0: U[i, k] = 1
            else: U[i, k] += .5; U[i, min(k + 1, m - 1)] += .5
    U = U[:, U.any(0)]
    return U @ np.linalg.pinv(U)
def resid(c, kind, phase, T=64, M=8):
    H, W = c.shape
    out = np.zeros_like(c)
    cache = {}
    for y0 in range(0, H, T):
        for x0 in range(0, W, T):
            ya, yb = max(0, y0 - M), min(H, y0 + T + M); xa, xb = max(0, x0 - M), min(W, x0 + T + M)
            ya -= (ya - phase[0]) % 2 * 0; xa -= 0
            py = (ya + phase[0]) % 2; px = (xa + phase[1]) % 2
            Py = cache.setdefault(("y", yb - ya, py), up_matrix(yb - ya, kind, py))
            Px = cache.setdefault(("x", xb - xa, px), up_matrix(xb - xa, kind, px))
            blk = c[ya:yb, xa:xb]
            r = blk - Py @ blk @ Px.T
            out[y0:min(H, y0+T), x0:min(W, x0+T)] = r[y0 - ya:y0 - ya + min(T, H - y0), x0 - xa:x0 - xa + min(T, W - x0)]
    return out
for f in files[:3]:
    im = np.asarray(Image.open(f).convert("YCbCr")).astype(np.float64)
    print(f.split("/")[-1], Image.open(f).layer if hasattr(Image.open(f), "layer") else "", im.shape)
    cb = im[:600, :800, 1]
    hp = cb - cv.GaussianBlur(cb, (0, 0), 1.0)
    print("  chroma detail rms", np.sqrt((hp ** 2).mean()))
    for kind in ("nearest", "fancy", "linear"):
        for ph in ((0, 0), (1, 1), (0, 1)):
            r = resid(cb, kind, ph)
            print("  ", kind, ph, round(float(np.sqrt((r[8:-8, 8:-8] ** 2).mean())), 3))
