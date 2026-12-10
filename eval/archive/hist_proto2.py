import numpy as np, cv2 as cv, skimage.data as d
from gui.sherloq_app.bench.forge import jpeg

def boundary(g, axis):
    # discontinuity at boundary k|k+1 beyond the local linear trend
    g = g.astype(np.float64)
    if axis == 0: g = g.T
    d1 = np.diff(g, axis=1)            # d1[:, k] = g[k+1]-g[k]
    b = np.abs(d1[:, 1:-1] - 0.5 * (d1[:, :-2] + d1[:, 2:]))  # boundary k = 1..W-3
    return b  # column j corresponds to boundary k=j+1

def offset(g, axis, strips=16):
    b = boundary(g, axis)
    k = np.arange(b.shape[1]) + 1
    phase = k % 8  # boundary between k and k+1 -> grid starts at k+1
    rows = np.array_split(np.arange(b.shape[0]), strips)
    votes = []
    prof_all = np.array([b[:, phase == p].mean() for p in range(8)])
    for r in rows:
        prof = np.array([b[r][:, phase == p].mean() for p in range(8)])
        votes.append(int(np.argmax(prof)))
    best = int(np.argmax(prof_all))
    agree = np.mean(np.array(votes) == best)
    return (best + 1) % 8, round(float(agree), 2), round(float(prof_all[best] / np.median(prof_all)), 3)

def grid(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return offset(g, 0), offset(g, 1)

for name in ["astronaut", "coffee", "chelsea", "rocket"]:
    img = cv.cvtColor(getattr(d, name)(), cv.COLOR_RGB2BGR)
    print(name)
    print("  png", grid(img))
    print("  q95", grid(jpeg(img, 95)), "q80", grid(jpeg(img, 80)))
    c = jpeg(img, 80)[3:, 5:]
    print("  q80 crop(3,5) png", grid(c))
    print("  q80 crop(3,5) q95", grid(jpeg(c, 95)))
    print("  png crop(3,5)", grid(img[3:, 5:]))
