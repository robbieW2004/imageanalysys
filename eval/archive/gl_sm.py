import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gl_doc import page
from gui.sherloq_app.core import glyphs as G
rng = np.random.default_rng(1)
cases = []
for name, cfg in [("scan", dict(noise=3.0, q=90)), ("photo", dict(noise=5.0, q=85, photo=True, blur=1.2)), ("q75", dict(noise=2.5, q=75))]:
    for k in range(4):
        img = page(200 + k, **cfg); gl = G.analyse(img).glyphs
        hs = np.array([g.box[3] for g in gl]); ws = np.array([g.box[2] for g in gl])
        for _ in range(200):
            i, j = rng.integers(len(gl), size=2)
            if abs(hs[i] - hs[j]) <= 1 and abs(ws[i] - ws[j]) <= 3 and abs(gl[i].box[1] - gl[j].box[1]) > 50: break
        x, y, w, h = gl[i].box; tx, ty = gl[j].box[:2]
        f = img.copy(); f[ty - 2:ty + h + 2, tx - 2:tx + w + 2] = img[y - 2:y + h + 2, x - 2:x + w + 2]
        f = cv.imdecode(cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, cfg["q"]])[1], 1)
        cases.append((name, f, (x, y), (tx, ty)))
for sm in (0.0, 0.7, 1.0, 1.5):
    out = []
    for name, f, (x, y), (tx, ty) in cases:
        r = G.analyse(f, threshold=1.0, smooth=sm)
        near = lambda b, X, Y: abs(b[0] - X) <= 3 and abs(b[1] - Y) <= 3
        true = [c.ratio for c in r.clones if (near(r.glyphs[c.a].box, x, y) and near(r.glyphs[c.b].box, tx, ty)) or (near(r.glyphs[c.b].box, x, y) and near(r.glyphs[c.a].box, tx, ty))]
        other = sorted(c.ratio for c in r.clones if c.ratio not in true)
        out.append((name, true[0] if true else np.nan, other[0] if other else 1.0))
    print(f"smooth {sm}: " + " ".join(f"{n[0]}{t:.2f}/{o:.2f}" for n, t, o in out), flush=True)
