import cv2 as cv, numpy as np, os, warnings
TEX = float(os.environ.get('TEX', '2.5')); SCALE = int(os.environ.get('SCALE', '2'))
K = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], np.float32)
C = 6 * np.sqrt(2 / np.pi)

def lum(img):
    return cv.cvtColor(img, cv.COLOR_BGR2YCrCb)[..., 0].astype(np.float32) if img.ndim == 3 else img.astype(np.float32)

def blocks(y, B):
    if SCALE > 1:
        h, w = y.shape; y = cv.resize(y[:h//SCALE*SCALE, :w//SCALE*SCALE], None, fx=1/SCALE, fy=1/SCALE, interpolation=cv.INTER_AREA) * SCALE
        B //= SCALE
    r = np.abs(cv.filter2D(y, -1, K, borderType=cv.BORDER_REFLECT))
    s = cv.GaussianBlur(y, (0, 0), 1.5)
    g = np.hypot(cv.Sobel(s, cv.CV_32F, 1, 0), cv.Sobel(s, cv.CV_32F, 0, 1))
    thr = np.quantile(g[::2, ::2], 0.5)
    h, w = y.shape; H, W = h // B, w // B
    def cut(a): return a[:H*B, :W*B].reshape(H, B, W, B).transpose(0, 2, 1, 3).reshape(H, W, B*B)
    rr, gg, yy = cut(r), cut(g), cut(y) / SCALE
    flat = gg < thr
    n = flat.sum(-1)
    sig = np.where(flat, rr, 0).sum(-1) / np.maximum(n, 1) / C
    mean = yy.mean(-1)
    clip = ((yy <= 2) | (yy >= 253)).mean(-1)
    gmed = np.median(gg, -1)
    base = (n >= 0.25 * B * B) & (clip < 0.02) & (sig > 0)
    return mean, sig, base, gmed

def curve(mean, sig, ok, bins=12, q=0.4):
    edges = np.quantile(mean[ok], np.linspace(0, 1, bins + 1))
    c, v = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = ok & (mean >= a) & (mean <= b)
        if sel.sum() >= 8:
            c.append(np.median(mean[sel])); v.append(np.quantile(sig[sel], q))
    return np.array(c), np.array(v)

def windows(lr, ok, k=3):
    H, W = lr.shape; p = k // 2
    v = np.pad(np.where(ok, lr, np.nan), p, constant_values=np.nan)
    st = np.lib.stride_tricks.sliding_window_view(v, (k, k)).reshape(H, W, k * k)
    cnt = np.isfinite(st).sum(-1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); med = np.nanmedian(st, -1)
    med[cnt < (k * k) // 2 + 1] = np.nan
    return med

def analyse(img, B=32):
    m, s, base, gmed = blocks(lum(img), B)
    c, v = curve(m, s, base)
    cur = np.interp(m, c, v)
    tex = gmed / (0.71 * np.maximum(s, cur))
    ok = base & (tex < TEX * np.median(tex[base]))
    c, v = curve(m, s, ok)
    cur = np.interp(m, c, v)
    lr = np.log(np.maximum(s, 1e-3) / cur)
    wm = windows(lr, ok)
    f = np.isfinite(wm)
    med = np.median(wm[f]); mad = 1.4826 * np.median(np.abs(wm[f] - med))
    return dict(tex=tex, mean=m, sig=s, ok=ok, c=c, v=v, lr=lr, z=(wm - med) / max(mad, .03), d=wm - med, mad=mad)
