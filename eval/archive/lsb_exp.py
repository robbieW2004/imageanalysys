import sys, time; S=sys.argv[1]
import numpy as np, cv2 as cv, skimage.data as sd
from gui.sherloq_app.core import stego_lsb as L
big = cv.imread(S + "/big12mp.jpg")
rng = np.random.default_rng(0)
covers = {"big/3": cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA), "big jpeg 12MP": big}
for n in ("astronaut", "coffee", "chelsea", "rocket", "immunohistochemistry", "hubble_deep_field", "camera", "page", "text"):
    im = getattr(sd, n)()
    covers[n] = cv.cvtColor(im, cv.COLOR_RGB2BGR) if im.ndim == 3 else im
for n, c in covers.items():
    t = time.time(); r = L.analyse(c)
    print(f"{n:22s}", " ".join(f"{x.name[0]}:{x.spa:.3f}/{x.rs:.3f}" for x in r.channels), "flag" if r.flagged else "", f"{time.time()-t:.2f}s")
def embed(x, p, seq=False):
    y = x.copy(); f = y.reshape(-1)
    if seq:
        n = int(p * f.size); f[:n] = (f[:n] & 0xFE) | rng.integers(0, 2, n).astype(np.uint8)
    else:
        m = rng.random(f.shape) < p; f[m] = (f[m] & 0xFE) | rng.integers(0, 2, m.sum()).astype(np.uint8)
    return y
c = covers["big/3"]
for p in (0.02, 0.05, 0.1, 0.5, 1.0):
    r = L.analyse(embed(c, p)); print("random", p, [(round(x.spa, 3), round(x.rs, 3)) for x in r.channels], [x.name for x in r.flagged])
r = L.analyse(embed(c, 0.3, seq=True)); print("seq 0.3", [(round(x.spa, 3), round(x.rs, 3), x.sequential) for x in r.channels])
loc = c.copy(); loc[200:500, 300:800] = embed(c[200:500, 300:800], 1.0)
r = L.analyse(loc); m = r.block_map; print("local block map inside", m[200//64+1:500//64, 300//64+1:800//64].mean().round(3), "outside", np.r_[m[:2].ravel(), m[-4:].ravel()].mean().round(3), "max outside", np.r_[m[:2].ravel(), m[-4:].ravel()].max().round(3))
t = time.time(); L.analyse(cv.resize(big, None, fx=2, fy=2)); print("48MP", time.time() - t)
