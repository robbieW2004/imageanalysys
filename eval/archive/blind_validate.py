import time, numpy as np, cv2 as cv, skimage.data as d, sys
from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.bench import forge
from gui.sherloq_app.core import detectability as dt
imgs = {"astronaut": cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR), "coffee": cv.cvtColor(d.coffee(), cv.COLOR_RGB2BGR)}
cell = 48
for det_name, edit in [("wavelet_noise", "noise"), ("ela", "recompress"), ("minmax", "median")]:
    run = lambda im: DETECTORS[det_name].run(im)[0]
    hits = {True: [], False: []}
    for iname, img in imgs.items():
        img = forge.jpeg(img, 90)
        t = time.time()
        rank = dt.blind_spot_map(img, run, forge.EDITS[edit], cell=cell, spacing=3, seed=0)
        pred = rank > 0.95
        ref = dt.local_contrast(dt.cell_means(run(img), cell))
        rng = np.random.default_rng(123)
        rows, cols = rank.shape
        for trial in range(60):  # independent edit: one cell, different seed
            r, c = rng.integers(1, rows - 1), rng.integers(1, cols - 1)
            g = np.zeros_like(pred); g[r, c] = True
            ed, _ = forge.EDITS[edit](img, dt.expand(g, cell, img.shape[:2]), rng)
            con = dt.local_contrast(dt.cell_means(run(ed), cell))
            found = dt.rank_against_reference(con[r:r+1, c], ref)[0] > 0.95
            hits[bool(pred[r, c])].append(found)
        print(f"{det_name:14s} {iname:9s} coverage {pred.mean():.2f} ({time.time()-t:.1f}s)")
    v, b = np.array(hits[True]), np.array(hits[False])
    print(f"   {det_name}/{edit}: caught in 'visible' cells {v.mean() if len(v) else float('nan'):.2f} (n={len(v)}), in 'blind' cells {b.mean() if len(b) else float('nan'):.2f} (n={len(b)})")
