import numpy as np, cv2 as cv, glob
from PIL import Image
def load(f, rng, size=(1200, 1600)):
    im = np.asarray(Image.open(f).convert("RGB"))
    H, W = im.shape[:2]
    y = int(rng.integers(0, H - size[0])); x = int(rng.integers(0, W - size[1]))
    return im[y:y + size[0], x:x + size[1]].copy()
def forge(base, donor, kind, rng, n=160):
    img = base.copy(); H, W = img.shape[:2]
    y, x = int(rng.integers(50, H - n - 50)), int(rng.integers(50, W - n - 50))
    if kind == "scaled":
        s = float(rng.uniform(0.6, 0.9)); m = int(n / s) + 2
        dy, dx = int(rng.integers(0, donor.shape[0] - m)), int(rng.integers(0, donor.shape[1] - m))
        patch = cv.resize(donor[dy:dy + m, dx:dx + m], None, fx=s, fy=s, interpolation=cv.INTER_LINEAR)[:n, :n]
    elif kind == "shifted":
        dy, dx = int(rng.integers(0, donor.shape[0] - n) | 1), int(rng.integers(0, donor.shape[1] - n) | 1)
        if (dy - y) % 2 == 0: dy += 1
        if (dx - x) % 2 == 0: dx += 1
        dy = min(dy, donor.shape[0] - n - 1); dx = min(dx, donor.shape[1] - n - 1)
        patch = donor[dy:dy + n, dx:dx + n]
    elif kind == "text":
        patch = img[y:y + n, x:x + n].copy()
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        for k in range(4):
            cv.putText(patch, "12%d.5" % k, (4, 30 + 38 * k), cv.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv.LINE_AA)
    elif kind == "clone":
        dy, dx = int(rng.integers(0, H - n)), int(rng.integers(0, W - n))
        patch = base[dy:dy + n, dx:dx + n]
        if (dy - y) % 2 == 0 and (dx - x) % 2 == 0: patch = base[min(dy + 1, H - n):min(dy + 1, H - n) + n, dx:dx + n]
    img[y:y + n, x:x + n] = patch
    return img, (x, y, n, n)
def save(img, mode, q=None):
    import io
    b = io.BytesIO()
    if mode == "png": Image.fromarray(img).save(b, "PNG")
    else: Image.fromarray(img).save(b, "JPEG", quality=q, subsampling=0)
    b.seek(0); return np.asarray(Image.open(b).convert("RGB"))
