"""Exemplar based inpainting (Criminisi, Perez, Toyama style) for test data."""
import numpy as np, cv2 as cv

def criminisi(img, hole, patch=9, search=None):
    """img BGR uint8, hole bool mask; fills the hole patch by patch from the known region."""
    img = img.copy().astype(np.float32)
    known = ~hole.copy()
    h, w = hole.shape
    r = patch // 2
    conf = known.astype(np.float32)
    gray = cv.cvtColor(img.astype(np.uint8), cv.COLOR_BGR2GRAY).astype(np.float32)
    # candidate source patches: fully known
    while not known.all():
        front = known.astype(np.uint8) - cv.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8))
        border = (cv.dilate(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~known
        ys, xs = np.nonzero(border)
        if len(ys) == 0:
            break
        # priority: confidence times data term (isophote strength)
        c = cv.blur(conf, (patch, patch))
        gy = cv.Sobel(gray, cv.CV_32F, 0, 1); gx = cv.Sobel(gray, cv.CV_32F, 1, 0)
        gm = np.hypot(gx, gy) * known
        data = cv.dilate(gm, np.ones((3, 3), np.uint8)) / 255.0 + 1e-3
        pri = c[ys, xs] * data[ys, xs]
        k = int(np.argmax(pri)); y, x = ys[k], xs[k]
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, h), max(x - r, 0), min(x + r + 1, w)
        tmpl = img[y0:y1, x0:x1]
        m = known[y0:y1, x0:x1]
        if search:
            sy0, sy1, sx0, sx1 = max(y0 - search, 0), min(y1 + search, h), max(x0 - search, 0), min(x1 + search, w)
        else:
            sy0, sy1, sx0, sx1 = 0, h, 0, w
        region = img[sy0:sy1, sx0:sx1]
        mask3 = np.repeat(m[..., None], 3, 2).astype(np.float32)
        res = cv.matchTemplate(region, tmpl, cv.TM_SQDIFF, mask=mask3)
        # sources must be fully known
        kn = known[sy0:sy1, sx0:sx1].astype(np.float32)
        full = cv.erode(kn, np.ones((y1 - y0, x1 - x0), np.uint8), anchor=(0, 0), borderType=cv.BORDER_CONSTANT, borderValue=0)
        full = full[: res.shape[0], : res.shape[1]]
        res[full < 1] = np.inf
        res[~np.isfinite(res)] = np.inf
        by, bx = np.unravel_index(int(np.argmin(res)), res.shape)
        src = region[by : by + (y1 - y0), bx : bx + (x1 - x0)]
        fill = ~m
        img[y0:y1, x0:x1][fill] = src[fill]
        gray[y0:y1, x0:x1][fill] = cv.cvtColor(src.astype(np.uint8), cv.COLOR_BGR2GRAY).astype(np.float32)[fill]
        conf[y0:y1, x0:x1][fill] = c[y, x]
        known[y0:y1, x0:x1] = True
    return np.clip(img, 0, 255).astype(np.uint8)
