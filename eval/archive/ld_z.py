import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ld_eval import segment, clicks, W, H, C, SC
from gui.sherloq_app.core import distortion as LD
zs = []; errs = []
for s in range(200):
    rng = np.random.default_rng(1000 + s)
    for _ in range(5):
        a, b = segment(rng, rng.uniform(800, 2000))
        e = LD.Edge(clicks(a, b, 7, -0.12, rng))
        f = LD.fit_edge(e, W, H, seed=s)
        errs.append((f.k + 0.12) / f.sd)
errs = np.array(errs)
print("tails", [(t, np.mean(np.abs(errs) > t).round(4)) for t in (3, 3.5, 4, 4.5)]); print("per edge (k - true)/sd: sd", errs.std().round(2), "MAD sd", (1.4826*np.median(np.abs(errs - np.median(errs)))).round(2), "mean", errs.mean().round(2), "share >3", np.mean(np.abs(errs) > 3).round(4))
c = 0
for s in range(200):
    rng = np.random.default_rng(1000 + s)
    for _ in range(5):
        a, b = segment(rng, rng.uniform(800, 2000))
        pts = clicks(a, b, 7, -0.12, rng)
        f = LD.fit_edge(LD.Edge(pts), W, H, seed=s)
        if abs((f.k + 0.12) / f.sd) > 4 and c < 6:
            c += 1
            mid = (np.array(a) + np.array(b)) / 2
            draws = LD.fit_k(np.array(pts)[None] + np.random.default_rng(0).normal(0, 1, (300, 7, 2)), C, SC)
            print(f"k {f.k:.4f} sd {f.sd:.4f} len {np.hypot(*(np.array(b)-a)):.0f} rmid {np.hypot(*(mid - C))/SC:.2f} bow {f.curvature_px:.1f} draws pct {np.percentile(draws,[1,25,50,75,99]).round(3)}")
