import os, time
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv, numpy as np
from cm_lib import features, zernike_kernels

HASH_DIMS = 5
NORM = False
BUCKET = 1.0
SEEDS = 2
POOL = ThreadPoolExecutor(os.cpu_count() or 1)

def patchmatch(F, valid, dmin, stride=2, iters=6, seed=0):
    rng = np.random.default_rng(seed)
    h, w, c = F.shape
    Ff = np.ascontiguousarray(F.reshape(-1, c))
    vf = valid.ravel()
    qy, qx = np.mgrid[0:h:stride, 0:w:stride].astype(np.int32)
    gh, gw = qy.shape
    qy = qy.ravel(); qx = qx.ravel()
    Q = Ff[qy * w + qx]
    n = qy.size
    cuts = np.linspace(0, n, 4 * (os.cpu_count() or 1) + 1).astype(int)
    d2 = dmin * dmin

    def part(a, b, oy, ox):
        ty = qy[a:b] + oy[a:b]; tx = qx[a:b] + ox[a:b]
        ok = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
        ok &= oy[a:b].astype(np.int64) ** 2 + ox[a:b].astype(np.int64) ** 2 >= d2
        t = np.where(ok, ty * w + tx, 0)
        ok &= vf[t]
        d = np.take(Ff, t, axis=0); d -= Q[a:b]
        e = np.einsum("ij,ij->i", d, d)
        e[~ok] = np.inf
        return e

    def cost(oy, ox):
        return np.concatenate(list(POOL.map(lambda k: part(cuts[k], cuts[k + 1], oy, ox), range(len(cuts) - 1))))

    def rand_off():
        return (rng.integers(0, h, n, dtype=np.int32) - qy, rng.integers(0, w, n, dtype=np.int32) - qx)

    oy, ox = rand_off(); best = cost(oy, ox)

    def tryc(cy, cx):
        nonlocal oy, ox, best
        e = cost(cy, cx); b = e < best
        oy[b] = cy[b]; ox[b] = cx[b]; best[b] = e[b]

    # hashing seeds: targets bucketed on leading principal components
    tv = np.flatnonzero(vf)
    if tv.size > 1:
        X = Ff[tv[:: max(1, tv.size // 20000)]]
        mu = X.mean(0); _, sv, vt = np.linalg.svd(X - mu, full_matrices=False)
        P = vt[:HASH_DIMS]
        Pt = (Ff[tv] - mu) @ P.T
        Pq = (Q - mu) @ P.T
    def seeds():
        if tv.size <= 1:
            return
        shift = rng.random(HASH_DIMS) * BUCKET
        def key(Z):
            k = np.floor((Z + shift) / BUCKET).astype(np.int64)
            out = np.zeros(len(Z), np.int64)
            for j in range(HASH_DIMS):
                out = out * 4096 + (k[:, j] & 4095)
            return out
        kt = key(Pt); kq = key(Pq)
        order = np.argsort(kt, kind="stable"); ks = kt[order]
        lo = np.searchsorted(ks, kq, "left"); hi = np.searchsorted(ks, kq, "right")
        cnt = hi - lo
        has = cnt > 0
        for _ in range(SEEDS):
            pick = lo + (rng.random(n) * np.maximum(cnt, 1)).astype(np.int64)
            t = tv[order[np.minimum(pick, len(order) - 1)]]
            cy = (t // w - qy).astype(np.int32); cx = (t % w - qx).astype(np.int32)
            cy[~has] = oy[~has]; cx[~has] = ox[~has]
            tryc(cy, cx)

    for it in range(iters):
        seeds()
        G = lambda a: a.reshape(gh, gw)
        for step in (1, 3, 9):
            for ax, s in ((0, step), (0, -step), (1, step), (1, -step)):
                y1 = np.roll(G(oy), s, ax); x1 = np.roll(G(ox), s, ax)
                tryc(y1.ravel().copy(), x1.ravel().copy())
                if step == 1:
                    y2 = np.roll(G(oy), 2 * s, ax); x2 = np.roll(G(ox), 2 * s, ax)
                    tryc((2 * y1 - y2).ravel(), (2 * x1 - x2).ravel())
        r = max(h, w)
        while r >= 1:
            tryc(oy + rng.integers(-r, r + 1, n, dtype=np.int32), ox + rng.integers(-r, r + 1, n, dtype=np.int32))
            r //= 2
    return oy.reshape(gh, gw), ox.reshape(gh, gw), best.reshape(gh, gw)


def dlf(oy, ox, radius=4):
    h, w = oy.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    k = (2 * radius + 1,) * 2
    box = lambda a: cv.boxFilter(a, cv.CV_64F, k, normalize=True, borderType=cv.BORDER_REFLECT)
    Y = yy / 100; X = xx / 100
    m1 = box(np.ones_like(Y)); my = box(Y); mx = box(X)
    A = np.stack([np.stack([m1, my, mx], -1), np.stack([my, box(Y*Y), box(X*Y)], -1), np.stack([mx, box(X*Y), box(X*X)], -1)], -2)
    Ainv = np.linalg.pinv(A)
    res = np.zeros((h, w))
    for o in (oy.astype(np.float64), ox.astype(np.float64)):
        b = np.stack([box(o), box(Y * o), box(X * o)], -1)
        coef = np.einsum("hwij,hwj->hwi", Ainv, b)
        res += box(o * o) - np.einsum("hwi,hwi->hw", coef, b)
    return np.maximum(res, 0)


def detect(img, radius=8, dmin=40, stride=2, iters=6, eps=30.0, min_area=1000, tex=2.0, win=4, med=True, verbose=False):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t0 = time.time()
    F = features(gray, radius)
    g = gray.astype(np.float32); k = (2 * radius + 1,) * 2
    sd = np.sqrt(np.maximum(cv.blur(g * g, k) - cv.blur(g, k) ** 2, 0))
    valid = sd > tex
    if NORM and valid.any():
        F = F / (F[valid].std(0) + 1e-6)
    t1 = time.time()
    oy, ox, best = patchmatch(F, valid, dmin, stride, iters)
    t2 = time.time()
    if med:
        oy = cv.medianBlur(oy.astype(np.float32), 5).astype(np.int32) if False else _med(oy); ox = _med(ox)
    r = dlf(oy, ox, win)
    vq = valid[::stride, ::stride]
    m = (r < eps) & vq & np.isfinite(best)
    m = cv.medianBlur(m.astype(np.uint8), 5)
    n, lab, stats, _ = cv.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv.CC_STAT_AREA] * stride * stride >= min_area
    m = keep[lab].astype(np.uint8)
    mask = cv.resize(m, (gray.shape[1], gray.shape[0]), interpolation=cv.INTER_NEAREST).astype(bool)
    if verbose: print(f"feat {t1-t0:.1f}s pm {t2-t1:.1f}s post {time.time()-t2:.1f}s")
    return mask, (oy, ox, best, r, valid)

from scipy.ndimage import median_filter
def _med(a):
    return median_filter(a, size=5, mode="nearest")
