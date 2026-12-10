import sys; S = sys.argv[1]; sys.path.insert(0, S)
import numpy as np, cv2 as cv, skimage.data as sd
from dimple_lib import camera_jpeg
from gui.sherloq_app.core import dimples as D
big = cv.imread(S + "/big12mp.jpg")
srcs = {"big/3": cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA),
        "big/2": cv.resize(big, None, fx=1/2, fy=1/2, interpolation=cv.INTER_AREA)}
for n in ("astronaut", "coffee", "chelsea", "rocket", "immunohistochemistry", "hubble_deep_field"):
    srcs[n] = cv.cvtColor(getattr(sd, n)(), cv.COLOR_RGB2BGR)
worst = 0
for name, img in srcs.items():
    row = []
    for label, im in [("raw", img)] + [(f"lj{q}", cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)) for q in (50, 75, 90, 100)] + [("sim round 90", camera_jpeg(img, 90, "round"))]:
        d = D.analyse(im); row.append(f"{label}:{abs(d.t[d.best]):.0f}/{d.ratio:.1f}{'!' if d.present else ''}")
    print(name, " ".join(row))
src = srcs["big/3"]
rng = np.random.default_rng(0)
for amp in (0.1, 0.2, 0.3, 0.5):
    f = src.astype(np.float32)
    f[::8, ::8] -= amp
    im = np.clip(np.round(f + rng.uniform(-0.5, 0.5, f.shape) ), 0, 255).astype(np.uint8)
    d = D.analyse(im)
    print(f"impulse {amp}: present={d.present} t={d.t[d.best]:.1f} ratio={d.ratio:.1f} amp={d.amplitude:.2f}")
