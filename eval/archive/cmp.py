import sys, os, time, numpy as np
sys.path.insert(0, os.getcwd())
from gui.noiseprint.noiseprint import genNoiseprint
ref = np.load(sys.argv[1])
for key in ["small_51", "small_75", "small_90", "small_101", "big_90"]:
    src, qf = key.split("_")
    t = time.time(); out = genNoiseprint(ref[src], int(qf)); dt = time.time() - t
    r = ref[key]
    err = np.abs(out - r).max(); rel = err / np.abs(r).max()
    print(f"{key:10s} shape={out.shape==r.shape} maxabs={err:.2e} rel={rel:.2e} corr={np.corrcoef(out.ravel(), r.ravel())[0,1]:.8f} {dt:.1f}s")
