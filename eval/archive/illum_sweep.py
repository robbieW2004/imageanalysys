import numpy as np, cv2 as cv
import skimage.data as d
from gui.sherloq_app.bench import forge
from gui.sherloq_app.bench.metrics import pixel_auc
from gui.sherloq_app.core import illuminant as I
srcs = [cv.cvtColor(getattr(d, n)(), cv.COLOR_RGB2BGR) for n in ["astronaut","chelsea","coffee","rocket","immunohistochemistry","hubble_deep_field"]]
def expand(a, cell, shape):
    a = np.nan_to_num(a, nan=np.nanmedian(a) if np.isfinite(a).any() else 0)
    big = np.kron(a, np.ones((cell, cell))); out = np.zeros(shape); out[:big.shape[0], :big.shape[1]] = big; return out
cases = []
for img in srcs:
    for seed in range(5):
        out, mask, _ = forge.relight(img, np.random.default_rng(seed)); cases.append((out, mask))
for cell in (16, 24, 32):
    for share in (0.05, 0.1, 0.3):
        g, c = [], []
        for out, mask in cases:
            m = I.illuminant_map(out, cell=cell, grey_share=share)
            g.append(pixel_auc(expand(m.angle, cell, mask.shape), mask))
            c.append(pixel_auc(expand(I.neighbour_contrast(m, radius=max(2, 64 // cell)), cell, mask.shape), mask))
        print(cell, share, "global %.3f contrast %.3f" % (np.mean(g), np.mean(c)))
