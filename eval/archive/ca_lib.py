import numpy as np, cv2 as cv
def scene(seed, shape=(768, 1024)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 16, shape[1] // 16)).astype(np.float32)
    gray = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_NEAREST)  # sharp edges
    gray = cv.GaussianBlur(gray, (0, 0), 1.0) + rng.normal(0, 4, shape).astype(np.float32)
    tint = cv.resize(rng.uniform(0.85, 1.15, (4, 5, 3)).astype(np.float32), (shape[1], shape[0]))
    return np.clip(gray[..., None] * tint, 0, 255).astype(np.float32)
def aberrate(img, alpha_r=1.002, alpha_b=0.998, centre=None):
    h, w = img.shape[:2]
    cx, cy = centre if centre else (w / 2, h / 2)
    out = img.copy()
    for c, a in ((2, alpha_r), (0, alpha_b)):
        M = np.array([[a, 0, (1 - a) * cx], [0, a, (1 - a) * cy]], np.float32)
        out[..., c] = cv.warpAffine(img[..., c], M, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT)
    return np.clip(out + np.random.default_rng(9).normal(0, 1.0, out.shape), 0, 255).astype(np.uint8)
