import sys, numpy as np, cv2 as cv
import skimage.data as d
from gui.sherloq_app.bench import forge
from gui.sherloq_app.bench.metrics import pixel_auc
from gui.sherloq_app.core import illuminant as I
names = ["astronaut", "chelsea", "coffee", "rocket", "hubble_deep_field", "immunohistochemistry", "colorwheel", "retina"]
srcs = []
for n in names:
    try:
        im = getattr(d, n)()
    except Exception as e:
        continue
    if im.ndim == 3 and im.shape[2] == 3:
        srcs.append((n, cv.cvtColor(im, cv.COLOR_RGB2BGR)))
def expand(a, cell, shape):
    a = np.nan_to_num(a, nan=0.0)
    big = np.kron(a, np.ones((cell, cell)))
    out = np.zeros(shape); out[:big.shape[0], :big.shape[1]] = big; return out
res = {k: [] for k in ["edge_global","edge_contrast","grey_global","grey_contrast"]}
fa = []
for n, img in srcs:
    for seed in range(6):
        rng = np.random.default_rng(seed)
        out, mask, params = forge.relight(img, rng)
        for q in (None, 90):
            x = out if q is None else forge.jpeg(out, q)
            for meth in ("edge", "grey"):
                m = I.illuminant_map(x, method=meth)
                res[meth+"_global"].append(pixel_auc(expand(m.angle, m.cell, mask.shape), mask))
                res[meth+"_contrast"].append(pixel_auc(expand(I.neighbour_contrast(m), m.cell, mask.shape), mask))
    m0 = I.illuminant_map(img)
    print(n, img.shape, m0.summary())
for k, v in res.items():
    print(k, "pixel AUC mean %.3f median %.3f" % (np.mean(v), np.median(v)))
