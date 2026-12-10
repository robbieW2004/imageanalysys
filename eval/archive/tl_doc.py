import numpy as np, cv2 as cv
FONTS = [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX]
WORDS = "invoice total amount due date account number payment reference customer order quantity price tax balance".split()

def layout(seed, h=1400, w=1100, up=4):
    rng = np.random.default_rng(seed)
    font = FONTS[rng.integers(len(FONTS))]
    scale = rng.uniform(0.7, 1.0)
    items = []  # (text, x, y) at up resolution
    y = 90 * up
    while y < (h - 60) * up:
        x = 70 * up + int(rng.integers(0, 20))
        while True:
            t = rng.choice(WORDS) if rng.random() < 0.6 else f"{rng.integers(10, 99999)}.{rng.integers(0, 99):02d}"
            (tw, th), _ = cv.getTextSize(t, font, scale * up, up)
            if x + tw > (w - 70) * up: break
            items.append((t, x, y))
            x += tw + int(rng.integers(14, 22)) * up
        y += int(rng.integers(42, 52)) * up
    return dict(items=items, font=font, scale=scale, h=h, w=w, up=up, seed=seed)

def render(L, forge=None, kind=None, amount=0.0, noise=2.5, blur=0.8, q=None, ink=30, photo=False):
    """forge: index of the word changed; kind: shift (px), tilt (deg), dark (grey levels), blur (sigma)."""
    up, h, w = L["up"], L["h"], L["w"]
    rng = np.random.default_rng(L["seed"] + 1000)
    img = np.full((h * up, w * up), 245, np.uint8)
    for i, (t, x, y) in enumerate(L["items"]):
        if i == forge:
            continue
        cv.putText(img, t, (x, y), L["font"], L["scale"] * up, ink, up, cv.LINE_AA)
    if forge is not None:
        t, x, y = L["items"][forge]
        (tw, th), base = cv.getTextSize(t, L["font"], L["scale"] * up, up)
        pad = th
        layer = np.full((th + 2 * pad + base, tw + 2 * pad), 255, np.uint8)
        col = ink - amount if kind == "dark" else ink
        cv.putText(layer, t, (pad, pad + th), L["font"], L["scale"] * up, int(np.clip(col, 0, 255)), up, cv.LINE_AA)
        if kind == "size":  # scale about the baseline start
            M = np.float32([[1 + amount, 0, -amount * pad], [0, 1 + amount, -amount * (pad + th)]])
            layer = cv.warpAffine(layer, M, layer.shape[::-1], borderValue=255)
        if kind == "tilt":
            M = cv.getRotationMatrix2D((pad, pad + th), amount, 1.0)
            layer = cv.warpAffine(layer, M, layer.shape[::-1], borderValue=255)
        if kind == "blur":
            layer = cv.GaussianBlur(layer, (0, 0), amount * up)
        dy = int(round(amount * up)) if kind == "shift" else 0
        y0, x0 = y - pad - th + dy, x - pad
        region = img[y0 : y0 + layer.shape[0], x0 : x0 + layer.shape[1]]
        np.minimum(region, (layer.astype(np.float32) * 245 / 255).astype(np.uint8)[: region.shape[0], : region.shape[1]], out=region)
    img = cv.resize(img, (w, h), interpolation=cv.INTER_AREA).astype(np.float32)
    if photo:
        yy, xx = np.mgrid[0:h, 0:w]
        img = img * (0.8 + 0.2 * np.cos((xx - w / 2) / w * 2) * np.cos((yy - h / 2) / h * 2))
    img = cv.GaussianBlur(img, (0, 0), blur) + rng.normal(0, noise, (h, w))
    img = cv.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
    if q:
        img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_COLOR)
    return img

def word_box(L, i):
    t, x, y = L["items"][i]; up = L["up"]
    (tw, th), base = cv.getTextSize(t, L["font"], L["scale"] * up, up)
    return (x // up, (y - th) // up, tw // up, (th + base) // up)

def camera(img, seed, curl=4.0, tilt=0.04, defocus=1.6, q=85):
    """A phone photo of the page: perspective, page curl, defocus growing to one side, uneven light."""
    rng = np.random.default_rng(seed + 77)
    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # page curl: rows bend by up to `curl` px
    mapy = yy + curl * np.sin(np.pi * xx / w) * (yy / h - 0.5) * 2
    g = cv.remap(g, xx, mapy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    d = tilt * w
    dst = np.float32([[d * rng.uniform(0, 1), d * rng.uniform(0, 1)], [w - d * rng.uniform(0, 1), d * rng.uniform(0, 1)],
                      [w - d * rng.uniform(0, 1), h - d * rng.uniform(0, 1)], [d * rng.uniform(0, 1), h - d * rng.uniform(0, 1)]])
    g = cv.warpPerspective(g, cv.getPerspectiveTransform(src, dst), (w, h), borderMode=cv.BORDER_REPLICATE)
    blurred = cv.GaussianBlur(g, (0, 0), defocus)
    a = np.clip((xx / w) ** 1.5, 0, 1)
    g = g * (1 - a) + blurred * a
    g = g * (0.75 + 0.25 * np.cos((xx - w * 0.3) / w * 2.5) * np.cos((yy - h * 0.6) / h * 2))
    g = g + rng.normal(0, 2.0, g.shape)
    out = cv.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
    return cv.imdecode(cv.imencode(".jpg", out, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_COLOR)
