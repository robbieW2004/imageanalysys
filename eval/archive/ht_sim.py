import numpy as np, cv2 as cv

def screen(h, w, period, angle, phase=(0.0, 0.0)):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.radians(angle)
    u = xx * np.cos(a) + yy * np.sin(a) + phase[0]
    v = -xx * np.sin(a) + yy * np.cos(a) + phase[1]
    return (np.cos(2 * np.pi * u / period) + np.cos(2 * np.pi * v / period)) / 4 + 0.5

def halftone(gray, period=6.0, angle=45.0, up=4, paper=240, ink=25):
    """AM clustered dot print of a grey image (0..255), rendered at `up` times, scanned back."""
    h, w = gray.shape
    big = cv.resize(gray.astype(np.float32), (w * up, h * up), interpolation=cv.INTER_LINEAR)
    dark = 1 - big / 255.0
    dots = dark > screen(h * up, w * up, period * up, angle)
    out = np.where(dots, ink, paper).astype(np.float32)
    return cv.resize(out, (w, h), interpolation=cv.INTER_AREA)

def colour_halftone(bgr, period=6.0, up=3):
    """CMYK style: C 15, M 75, Y 0, K 45 degrees on the complements of the channels."""
    b, g, r = [c.astype(np.float32) for c in cv.split(bgr)]
    k = 255 - np.maximum(np.maximum(b, g), r)  # black generation
    h, w = b.shape
    out = np.full((h * up, w * up, 3), 245, np.float32)
    for chan, ang, idx in ((r, 15, 2), (g, 75, 1), (b, 0, 0)):
        c = (255 - chan - k * 0.6).clip(0, 255)
        big = cv.resize(c, (w * up, h * up)) / 255.0
        dots = big > screen(h * up, w * up, period * up, ang)
        out[..., idx] -= dots * 200
    big = cv.resize(k * 0.6, (w * up, h * up)) / 255.0
    dots = big > screen(h * up, w * up, period * up, 45)
    out[dots] = 25
    return cv.resize(out.clip(0, 255), (w, h), interpolation=cv.INTER_AREA)

def scan(img, blur=0.7, noise=2.0, q=90, seed=0):
    rng = np.random.default_rng(seed)
    img = cv.GaussianBlur(img, (0, 0), blur) + rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_COLOR) if q else img
