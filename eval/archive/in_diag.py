import numpy as np, sys
sys.path.insert(0, ".")
from in_eval import scene, I
rng = np.random.default_rng(7)
W, H = 4000, 3000
rows = []
for t in range(80):
    f = rng.uniform(0.6, 1.4) * W; pp = np.array([(W - 1) / 2, (H - 1) / 2])
    dirs = scene(rng, W, H, f, pp, 1.0)
    if min(len(d.segments) for d in dirs) < 3: continue
    r = I.estimate(dirs, W, H, seed=t)
    if not r.ok: continue
    if r.principal_cov is None: continue
    d = r.principal - pp; m = np.sqrt(d @ np.linalg.solve(r.principal_cov, d))
    ws = [abs(v[2]) / np.linalg.norm(v[:2]) * np.hypot(W, H) for v in r.vanishing]
    rows.append((m, r.centre_sigmas, abs(r.focal - f) / r.focal_sd, min(ws), r.invalid_share))
    print(f"m {m:5.2f} fz {rows[-1][2]:5.2f} minw {min(ws):.3f} inval {r.invalid_share:.2f} f {f:.0f} est {r.focal:.0f}+-{r.focal_sd:.0f}")
a = np.array(rows); print("m>3:", (a[:,0]>3).mean(), "fz>3:", (a[:,2]>3).mean())
