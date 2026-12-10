import numpy as np, cv2 as cv
FONTS = [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX]
def page(seed, size=(2200, 1700), noise=3.0, blur=0.8, q=90, photo=False):
    """A scanned looking document: lines of words and numbers."""
    rng = np.random.default_rng(seed)
    h, w = size
    up = 2  # render at 2x then downsample: sub-pixel variety
    img = np.full((h * up, w * up), 245, np.uint8)
    font = FONTS[rng.integers(len(FONTS))]
    y = 120 * up
    words = "invoice total amount due date account number payment reference customer order quantity price tax balance".split()
    while y < (h - 100) * up:
        x = 100 * up + int(rng.integers(0, 20))
        while x < (w - 300) * up:
            t = rng.choice(words) if rng.random() < 0.6 else f"{rng.integers(10, 99999)}.{rng.integers(0, 99):02d}"
            cv.putText(img, t, (x, y), font, 0.9 * up, 30, up, cv.LINE_AA)
            (tw, th), _ = cv.getTextSize(t, font, 0.9 * up, up)
            x += tw + int(rng.integers(20, 40)) * up // 2 + 1
        y += int(rng.integers(55, 70)) * up // 2 * 2
    img = cv.resize(img, (w, h), interpolation=cv.INTER_AREA).astype(np.float32)
    if photo:
        yy, xx = np.mgrid[0:h, 0:w]
        img = img * (0.8 + 0.2 * np.cos((xx - w / 2) / w * 2) * np.cos((yy - h / 2) / h * 2))
    img = cv.GaussianBlur(img, (0, 0), blur)
    img = img + rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_COLOR)
