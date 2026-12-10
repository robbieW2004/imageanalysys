import numpy as np, cv2 as cv, skimage.data as d, sys
from gui.sherloq_app.core import history as H
from gui.sherloq_app.bench.forge import jpeg
S="/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad"
for nm in sys.argv[1:]:
    img = cv.cvtColor(getattr(d, nm)(), cv.COLOR_RGB2BGR)
    cases = {}
    def w(name, fn, im, q=None):
        p = f"{S}/h_{nm}_{fn}"
        cv.imwrite(p, im, [cv.IMWRITE_JPEG_QUALITY, q] if q else [])
        cases[name] = p
    w("never jpeg, png", "png.png", img)
    w("q85 once", "q85.jpg", img, 85)
    c = jpeg(img, 70)[3:, 5:]
    w("q70, crop(3,5), q92", "c92.jpg", c, 92)
    w("q70, crop(3,5), png", "c.png", c)
    w("upscale 1.25, png", "up.png", cv.resize(img, None, fx=1.25, fy=1.25, interpolation=cv.INTER_LINEAR))
    w("upscale 1.25, q90", "up90.jpg", cv.resize(img, None, fx=1.25, fy=1.25, interpolation=cv.INTER_LINEAR), 90)
    w("q60 then q90", "q60q90.jpg", jpeg(img, 60), 90)
    w("q75 crop(8,16) q90", "c816.jpg", jpeg(img, 75)[8:, 16:], 90)
    print("########", nm)
    for name, p in cases.items():
        print("==", name)
        for s in H.reconstruct(cv.imread(p), p).steps:
            print(f"   {s.title} [{s.strength}]: {s.detail[:110]}")
