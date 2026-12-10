import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from cs_gen import load, save
from gui.sherloq_app.core import chroma as C
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for i in range(10):
    rng = np.random.default_rng(i)
    base = save(load(files[i % len(files)], rng), "png")[..., ::-1].copy()
    c = C.analyse(base)
    if not c.regions: continue
    print(i, files[i % len(files)].split("/")[-1], c.model.describe(), "floor", round(c.floor, 3), "informative", int(np.isfinite(c.ratio).sum()))
    for r in c.regions[:4]:
        x, y, w, h = r.box; by, bx = y // 16, x // 16
        patch = base[y:y + h, x:x + w]
        print("   ", r.box, r.blocks, round(r.ratio, 2), "detail", np.round(c.detail[by:by + h // 16, bx:bx + w // 16].max(), 1), "min/max px", patch.min(), patch.max(), "sat", np.round(np.ptp(patch.astype(int), axis=2).max(), 0))
