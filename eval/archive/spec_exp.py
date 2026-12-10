import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import spectrum as SP
def natural(seed, shape=(768, 1024)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (shape[0] // 24, shape[1] // 24, 3)).astype(np.float32)
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 12, img.shape).astype(np.float32), (0, 0), 0.7) + rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
def generated(seed, shape=(768, 1024)):
    """Transposed convolution style 2x upsampling with an uneven kernel: the checkerboard pattern of generators."""
    low = natural(seed, (shape[0] // 2, shape[1] // 2)).astype(np.float32)
    up = np.zeros((shape[0], shape[1], 3), np.float32)
    up[0::2, 0::2] = low
    k = np.array([[0.30, 0.55, 0.25], [0.55, 1.0, 0.45], [0.25, 0.45, 0.20]], np.float32)
    out = cv.filter2D(up, -1, k * 4 / k.sum())
    return np.clip(out, 0, 255).astype(np.uint8)
def jpg(x, q): return cv.imdecode(cv.imencode(".jpg", x, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
for name, img in [("natural", natural(1)), ("natural jpeg 85", jpg(natural(1), 85)), ("generated", generated(2)),
                  ("upscaled 1.5x", cv.resize(natural(3, (512, 683)), (1024, 768), interpolation=cv.INTER_LINEAR))]:
    s = SP.analyse(img)
    print(f"{name:18s} peaks {len(s.peaks)} off-grid {len(s.off_grid)} grid {len(s.grid)}", [(round(p.fx, 3), round(p.fy, 3), round(p.strength, 1)) for p in s.peaks[:6]])
nat, gen = natural(4), generated(5)
f = nat.copy(); f[200:456, 300:620] = gen[200:456, 300:620]
s = SP.analyse(f); m = SP.local_map(f, s)
print("partial fill peaks", [(round(p.fx, 3), round(p.fy, 3), round(p.strength, 1)) for p in s.peaks[:4]])
np.set_printoptions(precision=1, linewidth=250, suppress=True)
print(m)
