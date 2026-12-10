import sys, glob, time, cv2 as cv, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import jpeg_compat as JC
files = sorted(glob.glob("cam/real/*.jpg"))
rng = np.random.default_rng(5)
S = 1200
def crop(img):
    h, w = img.shape[:2]; y = max(0, (h - S) // 2 + 3); x = max(0, (w - S) // 2 + 5)
    return img[y:y + S, x:x + S].copy()
for i, f in enumerate(files[::3]):
    img = crop(cv.imread(f)); img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 80])[1], 1); h, w = img.shape[:2]
    donor = crop(cv.imread(files[(i + 17) % len(files)]))
    t = time.time(); c = JC.analyse(img); dt = time.time() - t
    res = [f"{f.split('/')[-1][:22]:22s} hist {int(c.jpeg_history)} Q {c.quality} err {c.quality_error:.1f} fp {int(c.incompatible.sum())}/{int(c.tested.sum())} {dt:.1f}s |"]
    s = 160; y0, x0 = rng.integers(0, h - s), rng.integers(0, w - s)
    gt = np.zeros((h, w), bool); gt[y0:y0 + s, x0:x0 + s] = True
    edits = {}
    e = img.copy(); patch = cv.resize(donor[:s * 2, :s * 2], (s, s), interpolation=cv.INTER_AREA); e[gt] = patch.reshape(-1, 3); edits["paste"] = e
    e = img.copy(); y1, x1 = rng.integers(0, h - s), rng.integers(0, w - s); e[gt] = img[y1:y1 + s, x1:x1 + s].reshape(-1, 3); edits["clone"] = e
    e = img.copy(); e[gt] = cv.GaussianBlur(img, (0, 0), 1.2)[gt]; edits["blur"] = e
    e = img.copy(); e[gt] = np.clip(img[gt].astype(int) + 6, 0, 255).astype(np.uint8); edits["bright+6"] = e
    e = img.copy(); e[gt] = np.clip(255 * (img[gt] / 255.0) ** 0.9, 0, 255).astype(np.uint8); edits["gamma"] = e
    for k, e in edits.items():
        c2 = JC.analyse(e); m = JC.expand(c2.incompatible, e.shape, c2.origin)
        out = (m.astype(bool) & ~cv.dilate(gt.astype(np.uint8), np.ones((17, 17))).astype(bool)).sum() / 64
        res.append(f"{k} {m[gt].mean():.2f}/{out:.0f}")
    print(" ".join(res), flush=True)
