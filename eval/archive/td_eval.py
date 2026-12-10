import sys, time, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from td_gen import *
from gui.sherloq_app.core import trackdots as T
N = int(sys.argv[2])
cfgs = [dict(dpi=600, rot=90.7), dict(dpi=600, rot=180.4), dict(dpi=600, rot=1.5)]
t0 = time.time()
for cfg in cfgs:
    found = dec = ok = 0; false = 0
    for i in range(N):
        rng = np.random.default_rng(i)
        fields = dict(minute=int(rng.integers(0, 60)), hour=int(rng.integers(0, 24)), day=int(rng.integers(1, 29)), month=int(rng.integers(1, 13)), year=2000 + int(rng.integers(5, 30)), serial=[int(x) for x in rng.integers(0, 100, 3)])
        g = docucolor_grid(**fields)
        c = dict(cfg); q = c.pop("q", 90)
        img = scan(page(rng, grid=g, **c), rng, q=q)
        r = T.analyse(img, c.get("dpi"))
        found += r.found; d = r.docucolor
        if d is not None:
            dec += 1
            ok += (d.minute, d.hour, d.day, d.month, d.year, d.serial) == (fields["minute"], fields["hour"], fields["day"], fields["month"], fields["year"], "%02d%02d%02d" % tuple(fields["serial"]))
        c2 = dict(c); 
        r0 = T.analyse(scan(page(rng, grid=g, dots=False, **c2), rng, q=q), c.get("dpi"))
        false += r0.found
        if i == 0: print(cfg, r.summary()[:300], "| clean:", r0.summary()[:100])
    print(cfg, f"pattern found {found}/{N}, decoded {dec}, correct {ok}; clean page found {false}/{N}", f"{time.time()-t0:.0f}s")
