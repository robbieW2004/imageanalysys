import sys, numpy as np, cv2 as cv
sys.path.insert(0, ".")
from gui.sherloq_app.core import cfa
def scene(seed, shape=(768, 1024)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 24, shape[1] // 24, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 25, img.shape).astype(np.float32), (0, 0), 1.2)
    return np.clip(img, 0, 255).astype(np.float32)
def capture(sc, code=cv.COLOR_BayerBG2BGR, noise=2.0, seed=0):
    rng = np.random.default_rng(seed)
    h, w = sc.shape[:2]
    raw = np.zeros((h, w), np.float32)
    # BG pattern: row0: B G, row1: G R (OpenCV BayerBG means 2nd row 2nd col... just sample consistently)
    raw[0::2, 0::2] = sc[0::2, 0::2, 0]; raw[0::2, 1::2] = sc[0::2, 1::2, 1]
    raw[1::2, 0::2] = sc[1::2, 0::2, 1]; raw[1::2, 1::2] = sc[1::2, 1::2, 2]
    raw = np.clip(raw + rng.normal(0, noise, raw.shape), 0, 255).astype(np.uint8)
    return cv.cvtColor(raw, code)
def jpg(x, q): return cv.imdecode(cv.imencode(".jpg", x, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
mask = np.zeros((768, 1024), bool); mask[200:456, 300:620] = True
by, bx = slice(200 // 16, 456 // 16), slice(300 // 16, 620 // 16)
for name, code in [("bilinear", cv.COLOR_BayerBG2BGR), ("EA", cv.COLOR_BayerBG2BGR_EA), ("VNG", cv.COLOR_BayerBG2BGR_VNG)]:
    a = capture(scene(1), code)
    m = cfa.analyse(a)
    print(f"{name:8s} authentic: strength {m.strength:.2f} phase {m.phase} share>0.5 {np.nanmean(m.prob > 0.5):.3f}")
    donors = {
        "resized": cv.resize(cv.resize(capture(scene(2), code), (700, 525), interpolation=cv.INTER_AREA), (1024, 768)),
        "odd shift": np.roll(capture(scene(2), code), 1, axis=1),
        "blurred": cv.GaussianBlur(a, (0, 0), 0.8),
        "aligned donor": capture(scene(2), code, seed=5),
    }
    for dn, d in donors.items():
        f = a.copy(); f[mask] = d[mask]
        for q in (None, 95, 90, 80):
            x = f if q is None else jpg(f, q)
            m = cfa.analyse(x)
            inside, outside = np.nanmean(m.prob[by, bx] > 0.5), np.nanmean(np.delete(m.prob, np.r_[by], 0) > 0.5)
            print(f"   {dn:13s} q={q}: present {m.present} strength {m.strength:.2f}  flagged inside {inside:.2f} outside {outside:.2f}  flipped inside {m.flipped[by, bx].mean():.2f}")
