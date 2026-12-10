import numpy as np, cv2 as cv, skimage.data as d, time
from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.bench import forge
from gui.sherloq_app.core import calibration as cal
rng = np.random.default_rng(0)
srcs = [d.astronaut(), d.coffee(), d.chelsea(), d.rocket(), d.immunohistochemistry(), d.hubble_deep_field()]
crops = []
for s in srcs:
    s = cv.cvtColor(s, cv.COLOR_RGB2BGR)
    for _ in range(8):
        y = rng.integers(0, s.shape[0] - 256 + 1); x = rng.integers(0, s.shape[1] - 256 + 1)
        crops.append(forge.jpeg(np.ascontiguousarray(s[y:y+256, x:x+256]), 90))
names = ["ela", "wavelet_noise", "minmax", "jpeg_ghost", "noiseprint"]
t = time.time()
clean = {n: np.array([DETECTORS[n].run(c)[1] for c in crops]) for n in names}
forged = {k: [] for k in ["splice", "noise", "resample", "double_jpeg"]}
for i, c in enumerate(crops):
    raw = c
    for k in forged:
        donor = crops[(i + 9) % len(crops)]
        f, m, _ = forge.OPERATIONS[k](raw, rng, donor)
        forged[k].append(forge.jpeg(f, 90))
fscore = {k: {n: np.array([DETECTORS[n].run(f)[1] for f in fs]) for n in names} for k, fs in forged.items()}
print("scored in %.0fs" % (time.time() - t))
N = len(crops)
def loo_p(n, s, exclude):
    ref = np.delete(clean[n], exclude)
    return cal.conformal_p(s, ref)
fp = []
for i in range(N):
    ps = [loo_p(n, clean[n][i], i) for n in names]
    fp.append(cal.bonferroni(ps))
fp = np.array(fp)
print(f"clean, combined p<=0.05: {np.mean(fp <= 0.05):.3f}  p<=0.1: {np.mean(fp <= 0.1):.3f}  (n={N})")
for n in names:
    pc = np.array([loo_p(n, clean[n][i], i) for i in range(N)])
    print(f"  {n:13s} clean p<=0.1 rate {np.mean(pc <= 0.1):.3f}")
for k in forged:
    comb = np.array([cal.bonferroni([loo_p(n, fscore[k][n][i], i) for n in names]) for i in range(N)])
    per = {n: np.mean([loo_p(n, fscore[k][n][i], i) <= 0.05 for i in range(N)]) for n in names}
    print(f"{k:12s} combined power at 0.05: {np.mean(comb <= 0.05):.2f}   " + "  ".join(f"{n}:{v:.2f}" for n, v in per.items()))
