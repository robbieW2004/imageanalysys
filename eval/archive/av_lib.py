import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import intrinsics as I
from gui.sherloq_app.core.geometry import Segment
LONG = 1600
def segments(img):
    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = min(1.0, LONG / max(g.shape)); small = cv.resize(g, None, fx=s, fy=s, interpolation=cv.INTER_AREA) if s < 1 else g
    L = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(small)[0]
    if L is None: return np.zeros((0, 4)), s
    L = L.reshape(-1, 4).astype(np.float64)
    ln = np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1])
    keep = ln >= 0.03 * np.hypot(*small.shape)
    return L[keep] / s, s
def _angles(L, v):
    """angle (deg) between each segment and the line from its midpoint to homogeneous v"""
    m = (L[:, :2] + L[:, 2:]) / 2; d = L[:, 2:] - L[:, :2]
    to = v[:2][None] - m * v[2]
    c = np.abs((d * to).sum(1)) / (np.linalg.norm(d, axis=1) * np.linalg.norm(to, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, 0, 1)))
def _vp(a, b):
    la = np.cross([*a[:2], 1], [*a[2:], 1]); lb = np.cross([*b[:2], 1], [*b[2:], 1]); v = np.cross(la, lb)
    n = np.linalg.norm(v); return v / n if n > 0 else None
def ransac(L, rng, iters=1500, tol=1.5):
    ln = np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]); p = ln / ln.sum()
    best, bs = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(L), 2, replace=False, p=p)
        v = _vp(L[i], L[j])
        if v is None: continue
        inl = _angles(L, v) < tol
        sc = ln[inl].sum()
        if sc > bs: best, bs = inl, sc
    return best, bs
def detect(img, seed=0, max_sets=3, min_lines=4):
    L, s = segments(img)
    rng = np.random.default_rng(seed)
    sets, rest = [], np.arange(len(L))
    for _ in range(max_sets):
        if len(rest) < min_lines: break
        inl, sc = ransac(L[rest], rng)
        if inl is None or inl.sum() < min_lines: break
        sets.append(rest[inl]); rest = rest[~inl]
    tol = 2.0 / s   # 2 px at the working scale
    dirs = [I.Direction([Segment((a, b), (c, d), tol) for a, b, c, d in L[k]], f"auto {n + 1}") for n, k in enumerate(sets)]
    return dirs, L
