import sys, glob, cv2 as cv, numpy as np
from ep_lib import *
files = sorted(glob.glob("cam/real/*.jpg"))
BINS = np.array([0, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 20])
def stats(img):
    g = gray(img); xs, ys, nx, ny = edges(g)
    ok, C, w, o, u, lo, hi = measure(profiles(g, xs, ys, nx, ny))
    return xs[ok], ys[ok], w[ok], (o[ok] + u[ok]) / 2
def curve(w, h):
    b = np.digitize(w, BINS) - 1
    med = np.array([np.median(h[b == i]) if (b == i).sum() > 20 else np.nan for i in range(len(BINS) - 1)])
    return med, b
def usm(img, r=1.0, a=1.0):
    bl = cv.GaussianBlur(img.astype(np.float32), (0, 0), r)
    return np.clip(img + a * (img - bl), 0, 255).astype(np.uint8)
rng = np.random.default_rng(1)
for i, f in enumerate(files[::6]):
    img = cv.imread(f); h, w_ = img.shape[:2]
    s = 400; y0, x0 = rng.integers(0, h - s), rng.integers(0, w_ - s)
    gt = np.zeros((h, w_), bool); gt[y0:y0+s, x0:x0+s] = True
    xs, ys, W, H = stats(img); med, b = curve(W, H)
    mad = np.median(np.abs(H - med[b]))
    row = [f"{f.split('/')[-1][:20]:20s} n {len(W)} curve " + " ".join(f"{m:+.2f}" if m == m else "  nan" for m in med) + f" mad {mad:.3f} |"]
    for name, e in [("usm", np.where(gt[..., None], usm(img, 1.0, 1.0), img)), ("blur", np.where(gt[..., None], cv.GaussianBlur(img, (0, 0), 1.0), img)),
                    ("clean", img)]:
        xs2, ys2, W2, H2 = stats(e)
        inside = gt[ys2.astype(int), xs2.astype(int)]
        b2 = np.clip(np.digitize(W2, BINS) - 1, 0, len(BINS) - 2)
        r = H2 - np.nan_to_num(med[b2])
        row.append(f"{name} n {inside.sum()} res {np.median(r[inside]):+.3f} out {np.median(r[~inside]):+.3f}")
    print(" ".join(row), flush=True)
