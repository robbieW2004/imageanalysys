import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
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
