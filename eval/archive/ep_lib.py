import cv2 as cv, numpy as np
R = 9; STEP = 0.5
OFF = np.arange(-R, R + STEP / 2, STEP)
def gray(img):
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
def edges(g, low=40, high=100, spacing=4):
    s = cv.GaussianBlur(g, (0, 0), 1.0)
    gx = cv.Sobel(s, cv.CV_32F, 1, 0, ksize=3); gy = cv.Sobel(s, cv.CV_32F, 0, 1, ksize=3)
    e = cv.Canny(np.clip(g, 0, 255).astype(np.uint8), low, high, L2gradient=True) > 0
    ys, xs = np.nonzero(e)
    # thin: keep one point per spacing cell
    key = (ys // spacing) * 100000 + xs // spacing
    _, idx = np.unique(key, return_index=True)
    ys, xs = ys[idx], xs[idx]
    m = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-6
    return xs.astype(np.float32), ys.astype(np.float32), gx[ys, xs] / m, gy[ys, xs] / m
def profiles(g, xs, ys, nx, ny):
    px = (xs[:, None] + OFF[None] * nx[:, None]).astype(np.float32)
    py = (ys[:, None] + OFF[None] * ny[:, None]).astype(np.float32)
    out = np.empty(px.shape, np.float32)
    for i in range(0, len(px), 30000):
        out[i:i + 30000] = cv.remap(g, px[i:i + 30000], py[i:i + 30000], cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
    return out
def measure(P, min_contrast=25):
    n = len(OFF); c = n // 2
    far_lo = P[:, :int(3 / STEP)]; far_hi = P[:, -int(3 / STEP):]   # offsets -9..-6.5 and 6.5..9
    lo = np.median(far_lo, 1); hi = np.median(far_hi, 1)
    C = hi - lo
    flat = (far_lo.std(1) < 0.06 * C) & (far_hi.std(1) < 0.06 * C)
    ok = (C > min_contrast) & flat & (lo > 4) & (hi < 250)
    N = (P - lo[:, None]) / np.maximum(C, 1)[:, None]
    near = slice(c - int(5 / STEP), c + int(5 / STEP) + 1)
    over = N[:, c:near.stop].max(1) - 1; under = -N[:, near.start:c + 1].min(1)
    # width: 10-90 crossing distance
    def cross(t):
        above = N >= t
        # first index from the left where the profile stays above t through the centre: use last below before centre+ ...
        i = np.argmax(above[:, near.start:near.stop], 1) + near.start
        i = np.clip(i, 1, n - 1)
        a, b = N[np.arange(len(N)), i - 1], N[np.arange(len(N)), i]
        return OFF[i - 1] + STEP * np.clip((t - a) / np.maximum(b - a, 1e-6), 0, 1)
    w = cross(0.9) - cross(0.1)
    # monotonic core
    ok &= (w > 0.2)
    return ok, C, w, over, under, lo, hi
