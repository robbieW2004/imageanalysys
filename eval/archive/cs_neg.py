import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from cs_gen import load, save
from gui.sherloq_app.core import chroma as C
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for i in [5, 0, 1, 2, 3, 4, 6, 7]:
    rng = np.random.default_rng(i)
    img = load(files[i % len(files)], rng)
    for tag, im in (("orig", img), ("x0.5", cv.resize(img, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)), ("x0.8", cv.resize(img, None, fx=0.8, fy=0.8, interpolation=cv.INTER_AREA))):
        for mode in ("png", 95):
            x = (save(im, "png") if mode == "png" else save(im, "jpg", 95))[..., ::-1].copy()
            c = C.analyse(x)
            print(i, tag, mode, c.model.describe() if c.model else None, "inf", int(np.isfinite(c.ratio).sum()), "reg", len(c.regions), [(a[:30], round(z)) for a, z in c.candidates])
