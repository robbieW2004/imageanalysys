import numpy as np, cv2 as cv, skimage.data as d, time
from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.bench import forge
from gui.sherloq_app.core import calibration as cal
rng = np.random.default_rng(0)
names = ["ela", "wavelet_noise", "minmax", "jpeg_ghost", "noiseprint"]
srcs = {"skin": d.skin(), "retina": d.retina()}
other = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
for sname, s in srcs.items():
    s = cv.cvtColor(s, cv.COLOR_RGB2BGR)
    crops = []
    for _ in range(40):
        y = rng.integers(0, s.shape[0] - 384 + 1); x = rng.integers(0, s.shape[1] - 384 + 1)
        crops.append(forge.jpeg(np.ascontiguousarray(s[y:y+384, x:x+384]), 90))
    t = time.time()
    clean = {n: np.array([DETECTORS[n].run(c)[1] for c in crops]) for n in names}
    N = len(crops)
    def ref_without(i):
        return cal.Reference("x", files=[""] * (N - 1), scores={n: list(np.delete(clean[n], i)) for n in names})
    cp = np.array([cal.combined_p({n: clean[n][i] for n in names}, ref_without(i)) for i in range(N)])
    print(f"{sname}: clean combined p<=0.05 {np.mean(cp<=0.05):.3f}, p<=0.1 {np.mean(cp<=0.1):.3f}")
    for k in ["splice", "noise", "resample", "double_jpeg", "median"]:
        ps = []
        for i, c in enumerate(crops):
            f, m, _ = forge.OPERATIONS[k](c, rng, cv.resize(other, (384, 384)))
            f = forge.jpeg(f, 90)
            q = {n: float(DETECTORS[n].run(f)[1]) for n in names}
            ps.append(cal.combined_p(q, ref_without(i)))
        ps = np.array(ps)
        print(f"   {k:12s} power p<=0.05 {np.mean(ps<=0.05):.2f}  p<=0.1 {np.mean(ps<=0.1):.2f}")
    print("   %.0fs" % (time.time() - t))
