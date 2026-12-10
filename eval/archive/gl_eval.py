import sys, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gl_doc import page
from gui.sherloq_app.core import glyphs as G
rng = np.random.default_rng(1)
cfgs = [("scan", dict(noise=3.0, q=90)), ("photo", dict(noise=5.0, q=85, photo=True, blur=1.2)), ("clean", dict(noise=1.0, q=95)), ("q75", dict(noise=2.5, q=75))]
for name, cfg in cfgs:
    fp, tp, n, ratios_true = 0, 0, 0, []
    t = time.time()
    for k in range(8):
        img = page(100 + k, **cfg)
        r0 = G.analyse(img)
        fp += len(r0.clones)
        gl = r0.glyphs
        # forge: copy one glyph onto another of the same height, far away
        hs = np.array([g.box[3] for g in gl]); ws = np.array([g.box[2] for g in gl])
        for _ in range(100):
            i, j = rng.integers(len(gl), size=2)
            if abs(hs[i] - hs[j]) <= 1 and abs(ws[i] - ws[j]) <= 3 and abs(gl[i].box[1] - gl[j].box[1]) > 50: break
        x, y, w, h = gl[i].box; tx, ty = gl[j].box[:2]
        f = img.copy(); f[ty - 2:ty + h + 2, tx - 2:tx + w + 2] = img[y - 2:y + h + 2, x - 2:x + w + 2]
        f = cv.imdecode(cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, cfg["q"]])[1], 1)
        r = G.analyse(f, threshold=1.0)
        hit = False
        for c in r.clones:
            a, b = r.glyphs[c.a].box, r.glyphs[c.b].box
            pa, pb = {(a[0], a[1]), (b[0], b[1])}, None
            near = lambda bx, X, Y: abs(bx[0] - X) <= 3 and abs(bx[1] - Y) <= 3
            if (near(a, x, y) and near(b, tx, ty)) or (near(b, x, y) and near(a, tx, ty)): hit = True; ratios_true.append(c.ratio)
        tp += hit; n += 1; others = [c.ratio for c in r.clones]; print("   ", np.round(ratios_true[-1:], 2) if hit else "miss", "lowest other", np.round(sorted(others)[:4], 2), flush=True)
        extra = len(r.clones) - hit
    print(f"{name}: noise {r0.noise:.2f} genuine {r0.genuine:.2f} glyphs {len(r0.glyphs)} pairs {r0.compared} | clean pages false pairs {fp} | copies found {tp}/{n} ratios {np.round(ratios_true,2)} | {time.time()-t:.0f}s", flush=True)
