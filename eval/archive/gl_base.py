import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gl_doc import page
from gui.sherloq_app.core import glyphs as G
def blank_baseline(gray, ink, size=(14, 10), n=3000, rng=np.random.default_rng(0)):
    far = cv.erode((~ink).astype(np.uint8), np.ones((size[0] + 6, size[1] + 6), np.uint8)) > 0
    ys, xs = np.nonzero(far)
    k = rng.integers(len(ys), size=(n, 2))
    out = []
    for a, b in k:
        pa = gray[ys[a]-size[0]//2: ys[a]-size[0]//2+size[0], xs[a]-size[1]//2: xs[a]-size[1]//2+size[1]]
        pb = gray[ys[b]-size[0]//2: ys[b]-size[0]//2+size[0], xs[b]-size[1]//2: xs[b]-size[1]//2+size[1]]
        if pa.shape != size or pb.shape != size: continue
        out.append(np.sqrt((((pa - pa.mean()) - (pb - pb.mean())) ** 2).mean()))
    return np.median(out)
for name, cfg in [("scan", dict(noise=3.0, q=90)), ("photo", dict(noise=5.0, q=85, photo=True, blur=1.2)), ("lownoise", dict(noise=1.5, q=92)), ("q75", dict(noise=2.5, q=75))]:
    img = page(300, **cfg); g = G._gray(img)
    glyphs, ink, inv = G.find_glyphs(g)
    r = G.analyse(img, threshold=0)
    print(name, "blank baseline", round(blank_baseline(g, ink), 2), "genuine median NN", round(r.genuine, 2))
