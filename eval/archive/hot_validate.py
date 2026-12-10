import numpy as np, cv2 as cv
import skimage.data as d
from gui.sherloq_app.core import hotpixels as H
from gui.sherloq_app.bench.forge import jpeg
names = ["astronaut", "chelsea", "coffee", "rocket", "immunohistochemistry"]
imgs = [cv.resize(cv.cvtColor(getattr(d, n)(), cv.COLOR_RGB2BGR), (640, 480)) for n in names]
rng = np.random.default_rng(0)
cams = [list(zip(rng.integers(2, 478, 40), rng.integers(2, 638, 40), rng.integers(0, 3, 40))) for _ in range(2)]
def plant(img, cam, strength=90):
    out = img.astype(np.int32).copy()
    for y, x, c in cam:
        out[y, x, c] += strength
    return np.clip(out, 0, 255).astype(np.uint8)
for q in (None, 95, 85):
    fp, rec, pairs_same, pairs_diff = [], [], [], []
    shots = {}
    for i, img in enumerate(imgs):
        clean = img if q is None else jpeg(img, q)
        fp.append(len(H.find(clean)))
        for k, cam in enumerate(cams):
            x = plant(img, cam)
            x = x if q is None else jpeg(x, q)
            found = H.find(x)
            pos = {(f.y, f.x) for f in found}
            rec.append(np.mean([any((y + a, xx + b) in pos for a in (-1, 0, 1) for b in (-1, 0, 1)) for y, xx, c in cam]))
            shots[(i, k)] = found
    for (i, k), fa in shots.items():
        for (j, l), fb in shots.items():
            if j <= i:
                continue
            m = H.match(fa, fb, (480, 640), tolerance=1)
            (pairs_same if k == l else pairs_diff).append(m.p_value)
    print(f"q={q}: clean false defects per image {np.mean(fp):.1f} (max {max(fp)}), recall {np.mean(rec):.2f}, "
          f"same camera max p {max(pairs_same):.2e}, other camera min p {min(pairs_diff):.3f}")
