import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import plane as P
W, H = 4000, 3000
def rotm(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry
def project(K, R, t, pts2):
    X = np.c_[pts2, np.zeros(len(pts2))]
    q = (K @ (R @ X.T + t[:, None])).T
    return q[:, :2] / q[:, 2:]
def make(rng, f, tilt=(15, 55)):
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
    R = rotm(rng.uniform(*tilt) * rng.choice([-1, 1]), rng.uniform(-30, 30), rng.uniform(-10, 10))
    t = np.array([rng.uniform(-0.8, 0.2), rng.uniform(-0.5, 0.2), rng.uniform(3, 6)])
    return K, R, t
rng = np.random.default_rng(0)
res = {k: [] for k in ("dist", "aspect", "aspect_exif", "fp", "tp5", "tp10")}
n = 0
while n < 300:
    f = rng.uniform(0.7, 1.3) * W
    K, R, t = make(rng, f)
    rect = np.array([[0, 0], [1.2, 0], [1.2, 0.8], [0, 0.8]])   # metres
    img = project(K, R, t, rect)
    if not ((img > 0) & (img < [W, H])).all(): continue
    if np.linalg.norm(img[1] - img[0]) < 400: continue
    n += 1
    noisy = img + rng.normal(0, 1.0, img.shape)
    pl = P.Plane(noisy, 1.2, 0.8, 2.0, None, (W, H))
    a, b = np.array([0.1, 0.1]), np.array([1.0, 0.65])
    ia, ib = project(K, R, t, np.array([a, b])) + rng.normal(0, 1.0, (2, 2))
    d = P.measure(pl, ia, ib)
    res["dist"].append((d.value - np.linalg.norm(a - b)) / d.sd)
    res.setdefault("dist_rel", []).append(abs(d.value / np.linalg.norm(a - b) - 1))
    s = P.solve(P.Plane(noisy, 1.2, None, 2.0, None, (W, H)))
    res["aspect"].append(abs(s.height / 0.8 - 1) if s.ok else np.nan)
    s = P.solve(P.Plane(noisy, 1.2, None, 2.0, f, (W, H)))
    res["aspect_exif"].append(abs(s.height / 0.8 - 1) if s.ok else np.nan)
    # genuine second rectangle (text box) on the plane
    box = np.array([[0.2, 0.2], [0.9, 0.2], [0.9, 0.45], [0.2, 0.45]])
    q = project(K, R, t, box) + rng.normal(0, 1.0, (4, 2))
    res["fp"].append(P.check_rectangle(pl, q).flagged)
    # pasted box: drawn with the plane turned by 5 / 10 degrees about its vertical axis around the box centre
    for ang, key in ((5, "tp5"), (10, "tp10")):
        Rp = R @ rotm(ang, 0, 0)
        cx = box.mean(0)
        Xb = np.c_[box - cx, np.zeros(4)]
        qq = (K @ (Rp @ Xb.T + (R @ np.r_[cx, 0] + t)[:, None])).T
        qq = qq[:, :2] / qq[:, 2:] + rng.normal(0, 1.0, (4, 2))
        res[key].append(P.check_rectangle(pl, qq).flagged)
z = np.array(res["dist"])
print(f"distance error median {100*np.median(res['dist_rel']):.2f}% p90 {100*np.percentile(res['dist_rel'],90):.2f}%, |z|>3 {np.mean(np.abs(z)>3):.3f}, z sd {np.std(z):.2f}")
for k in ("aspect", "aspect_exif"):
    a = np.array(res[k]); print(f"{k}: solved {np.isfinite(a).mean():.2f} median err {100*np.nanmedian(a):.1f}% p90 {100*np.nanpercentile(a,90):.1f}%")
for k in ("fp", "tp5", "tp10"): print(k, np.mean(res[k]))
