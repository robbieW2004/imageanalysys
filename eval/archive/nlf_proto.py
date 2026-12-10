import sys, glob, time, os
SCALE=int(os.environ.get('SCALE','1'))
import cv2 as cv, numpy as np

K = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], np.float32)

def blocks(y, B=32//SCALE):
    r = cv.filter2D(y, -1, K, borderType=cv.BORDER_REFLECT)
    gx = cv.Sobel(y, cv.CV_32F, 1, 0); gy = cv.Sobel(y, cv.CV_32F, 0, 1)
    g = np.hypot(gx, gy)
    thr = np.quantile(g[::4, ::4], 0.5)
    h, w = y.shape; H, W = h // B, w // B
    def cut(a): return a[:H*B, :W*B].reshape(H, B, W, B).transpose(0, 2, 1, 3).reshape(H, W, B*B)
    rr, gg, yy = cut(np.abs(r)), cut(g), cut(y)
    flat = gg < thr
    n = flat.sum(-1)
    rm = np.where(flat, rr, np.nan)
    sig = np.nanmean(rm, -1) / (6 * np.sqrt(2/np.pi))
    mean = yy.mean(-1)
    clip = ((yy <= 2) | (yy >= 253)).mean(-1)
    ok = (n >= 0.2 * B * B) & (clip < 0.01)
    return mean, sig, ok, n

def nlf(mean, sig, ok, bins=16, q=0.3):
    edges = np.quantile(mean[ok], np.linspace(0, 1, bins + 1))
    c, v = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = sig[ok & (mean >= a) & (mean <= b)]
        if len(s) >= 10:
            c.append((a + b) / 2); v.append(np.quantile(s, q))
    return np.array(c), np.array(v)

for f in sys.argv[1:]:
    img = cv.imread(f)
    y = cv.cvtColor(img, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)
    if SCALE == 2: y = cv.resize(y, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    t = time.time()
    m, s, ok, n = blocks(y)
    c, v = nlf(m, s, ok)
    cur = np.interp(m, c, v)
    lr = np.log(s / cur)[ok]
    print(f.split('/')[-1][:28].ljust(28), f"{time.time()-t:.2f}s ok {ok.mean():.2f} nlf {np.round(v[::3],2)} lr q05 {np.quantile(lr,.05):+.2f} q50 {np.median(lr):+.2f} q95 {np.quantile(lr,.95):+.2f}")
