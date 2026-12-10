import sys, time, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "/home/user/imageanalysys")
from in_eval import scene, I
rng = np.random.default_rng(1)
d = scene(rng, 4000, 3000, 3500, np.array([1999.5, 1499.5]), 1.0)
t = time.time(); r = I.estimate(d, 4000, 3000, f35=3500 / 5000 * I.DIAG_35); print(time.time() - t)
print(r.summary())
