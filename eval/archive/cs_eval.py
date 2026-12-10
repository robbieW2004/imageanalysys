import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from cs_gen import load, forge, save
from gui.sherloq_app.core import chroma as C
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
N = int(sys.argv[2]); modes = sys.argv[3].split(",")
t0 = time.time(); st = {}
for i in range(N):
    rng = np.random.default_rng(i)
    base = load(files[i % len(files)], rng)
    donor = load(files[(i * 7 + 3) % len(files)], np.random.default_rng(1000 + i))
    for mode in modes:
        q = None if mode == "png" else int(mode)
        sv = lambda im: (save(im, "png") if q is None else save(im, "jpg", q))[..., ::-1].copy()
        c = C.analyse(sv(base))
        s = st.setdefault((mode, "clean"), [0, 0, 0]); s[0] += c.subsampled; s[1] += bool(c.regions); s[2] += 1
        if i < 2: print(mode, "clean", c.summary()[:200], c.candidates)
        if c.model: print("  ", i, mode, c.model.describe(), "median ratio", np.nanmedian(c.ratio).round(2), "inf", int(np.isfinite(c.ratio).sum()), "regions", len(c.regions))
        for kind in ("scaled", "shifted", "text", "clone"):
            img, (x, y, n, _) = forge(base, donor, kind, np.random.default_rng(50 + i))
            r = C.analyse(sv(img))
            hit = any(a < x + n and x < a + w and b < y + n and y < b + h for a, b, w, h in (g.box for g in r.regions))
            other = sum(1 for (a, b, w, h) in (g.box for g in r.regions) if not (a < x + n and x < a + w and b < y + n and y < b + h))
            s = st.setdefault((mode, kind), [0, 0, 0]); s[0] += hit; s[1] += other > 0; s[2] += 1
for k, (a, b, n) in st.items():
    print(k, "subsampled/hit", f"{a}/{n}", "false region", f"{b}/{n}")
print(f"{time.time()-t0:.0f}s")
