import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gl_doc import page
from gui.sherloq_app.core import glyphs as G
rng = np.random.default_rng(3)
for name, cfg in [("scan", dict(noise=3.0, q=90)), ("photo", dict(noise=5.0, q=85, photo=True, blur=1.2)), ("lownoise", dict(noise=1.5, q=92)), ("q75", dict(noise=2.5, q=75))]:
    fp, found, n, found_png, fp_l, fp_j = 0, 0, 0, 0, 0, 0
    for k in range(12):
        img = page(300 + k, **cfg)
        r0 = G.analyse(img); fp += len(r0.clones)
        gl = r0.glyphs; hs = np.array([g.box[3] for g in gl]); ws = np.array([g.box[2] for g in gl])
        for _ in range(200):
            i, j = rng.integers(len(gl), size=2)
            if abs(hs[i] - hs[j]) <= 1 and abs(ws[i] - ws[j]) <= 3 and abs(gl[i].box[1] - gl[j].box[1]) > 50: break
        x, y, w, h = gl[i].box; tx, ty = gl[j].box[:2]
        f = img.copy(); f[ty - 2:ty + h + 2, tx - 2:tx + w + 2] = img[y - 2:y + h + 2, x - 2:x + w + 2]
        for q, tag in ((None, "png"), (cfg["q"], "jpg")):
            ff = f if q is None else cv.imdecode(cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
            r = G.analyse(ff)
            near = lambda b, X, Y: abs(b[0] - X) <= 3 and abs(b[1] - Y) <= 3
            hit = any((near(r.glyphs[c.a].box, x, y) and near(r.glyphs[c.b].box, tx, ty)) or (near(r.glyphs[c.b].box, x, y) and near(r.glyphs[c.a].box, tx, ty)) for c in r.clones)
            if tag == "png": found_png += hit; fp_l += len(r.clones) - hit
            else: found += hit; fp_j += len(r.clones) - hit
        n += 1
    print(f"{name}: genuine {r0.genuine:.2f} applicable {r0.applicable} | clean pages: false pairs {fp} in 12 | copy found lossless {found_png}/{n} (other pairs {fp_l}), after JPEG {found}/{n} (other pairs {fp_j})", flush=True)
files = sorted(glob.glob("cam/real/*.jpg"))
t = time.time(); tot = 0; imgs_fp = 0
for f in files[::3]:
    img = cv.imread(f); s = 1600 / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    r = G.analyse(img); tot += len(r.clones); imgs_fp += bool(r.clones)
print(f"camera photos: {imgs_fp}/{len(files[::3])} with clone pairs, {tot} pairs, {time.time()-t:.0f}s")
