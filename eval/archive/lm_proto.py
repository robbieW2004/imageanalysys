import sys, glob, numpy as np, cv2 as cv
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def hcf_com(h):
    H = np.abs(np.fft.fft(h))[: len(h) // 2 + 1]
    k = np.arange(len(H))
    return (k[1:] * H[1:]).sum() / H[1:].sum()
def hist(g): return np.bincount(g.ravel(), minlength=256).astype(float)
def adj_hist(g):
    a = g[:, :-1].ravel().astype(int) * 256 + g[:, 1:].ravel()
    return np.bincount(a, minlength=65536).reshape(256, 256).astype(float)
def hcf2(h2):
    H = np.abs(np.fft.fft2(h2))[:129, :129]
    k = np.arange(129)
    s = H.copy(); s[0, 0] = 0
    return (k[:, None] * s).sum() / s.sum() + (k[None, :] * s).sum() / s.sum()
def down(g):
    h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
    return ((g[:h:2, :w:2].astype(int) + g[1:h:2, :w:2] + g[:h:2, 1:w:2] + g[1:h:2, 1:w:2]) // 4).astype(np.uint8)
def ale(g):
    h = hist(g)
    i = np.arange(1, 255)
    mx = (h[i] > h[i - 1]) & (h[i] > h[i + 1]); mn = (h[i] < h[i - 1]) & (h[i] < h[i + 1])
    e = mx | mn
    return np.abs(2 * h[i][e] - h[i - 1][e] - h[i + 1][e]).sum() / g.size * 1e3
def feats(g):
    d = down(g)
    return hcf_com(hist(g)) / hcf_com(hist(d)), hcf2(adj_hist(g)) / hcf2(adj_hist(d)), ale(g)
def lsbm(g, rate, rng):
    m = rng.random(g.shape) < rate
    bit = rng.integers(0, 2, g.shape)
    need = m & ((g & 1) != bit)
    s = rng.choice([-1, 1], g.shape)
    s[g == 0] = 1; s[g == 255] = -1
    return np.where(need, g.astype(int) + s, g).astype(np.uint8)
res = {}
for i, f in enumerate(files[:40]):
    rng = np.random.default_rng(i)
    img = cv.imread(f, 0)
    for src in ("decoded", "down4"):
        g = img if src == "decoded" else cv.resize(img, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
        y, x = (g.shape[0] - 512) // 2, (g.shape[1] - 512) // 2
        g = g[y:y + 512, x:x + 512]
        for rate in (0, 0.25, 0.5, 1.0):
            res.setdefault((src, rate), []).append(feats(g if rate == 0 else lsbm(g, rate, rng)))
def auc(a, b):  # a cover scores, b stego; stego lower
    a = np.asarray(a); b = np.asarray(b)
    return ((b[:, None] < a[None]).mean())
for src in ("decoded", "down4"):
    c = np.array(res[(src, 0)])
    for rate in (0.25, 0.5, 1.0):
        s = np.array(res[(src, rate)])
        print(src, rate, "AUC hcf1 %.2f hcf2 %.2f ale %.2f" % (auc(c[:, 0], s[:, 0]), auc(c[:, 1], s[:, 1]), auc(c[:, 2], s[:, 2])))
