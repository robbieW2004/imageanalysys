import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import provenance as PV
files = sorted(glob.glob("cam/real/*.jpg")); idx_files, held = files[:70], files[70:]
rng = np.random.default_rng(0)
target = int(sys.argv[1])
for i in range(target + 1):
    host = None
    dpath = idx_files[rng.integers(len(idx_files))]
    hs = cv.imread(held[i]).shape if i == target else None
    # replicate rng draws exactly as pv_eval
    if i < target:
        H, W = PV.read(held[i]).shape[:2]; dh, dw = PV.read(dpath).shape[:2]
        s = int(0.15 * dw); rng.integers(0, dw - s); rng.integers(0, dh - s); rng.uniform(); rng.uniform()
        sc = 1; n = 0
        # can't replicate sizes cheaply without the same computations
        sc = rng  # placeholder
        continue
