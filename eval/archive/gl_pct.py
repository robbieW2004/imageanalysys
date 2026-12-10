import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gl_doc import page
from gui.sherloq_app.core import glyphs as G
rng = np.random.default_rng(5)
for name, cfg in [("scan", dict(noise=3.0, q=90)), ("photo", dict(noise=5.0, q=85, photo=True, blur=1.2)), ("lownoise", dict(noise=1.5, q=92)), ("q75", dict(noise=2.5, q=75))]:
    for k in range(3):
        img = page(400 + k, **cfg)
        r0 = G.analyse(img, threshold=0); nn = r0.nearest[np.isfinite(r0.nearest)]
        gl = r0.glyphs; hs = np.array([g.box[3] for g in gl]); ws = np.array([g.box[2] for g in gl])
        for _ in range(200):
            i, j = rng.integers(len(gl), size=2)
            if abs(hs[i] - hs[j]) <= 1 and abs(ws[i] - ws[j]) <= 3 and abs(gl[i].box[1] - gl[j].box[1]) > 50: break
        x, y, w, h = gl[i].box; tx, ty = gl[j].box[:2]
        f = img.copy(); f[ty - 2:ty + h + 2, tx - 2:tx + w + 2] = img[y - 2:y + h + 2, x - 2:x + w + 2]
        f = cv.imdecode(cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, cfg["q"]])[1], 1)
        r = G.analyse(f, threshold=3.0)
        near = lambda b, X, Y: abs(b[0] - X) <= 3 and abs(b[1] - Y) <= 3
        d = [c.ratio * r.genuine for c in r.clones if (near(r.glyphs[c.a].box, x, y) and near(r.glyphs[c.b].box, tx, ty)) or (near(r.glyphs[c.b].box, x, y) and near(r.glyphs[c.a].box, tx, ty))]
        p = np.percentile(nn, [0, 0.5, 1, 5, 10, 50])
        print(f"{name}: NN min/p0.5/p1/p5/p10/p50 {np.round(p, 2)} copy {np.round(min(d), 2) if d else None}", flush=True)
