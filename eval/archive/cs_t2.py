import io, numpy as np, cv2 as cv
from PIL import Image
rng = np.random.default_rng(0)
low = rng.integers(60, 200, (64, 64)).astype(np.uint8)
cb = cv.resize(low, (128, 128), interpolation=cv.INTER_NEAREST)
ycc = np.stack([np.full((128, 128), 128, np.uint8), cb, np.full((128, 128), 128, np.uint8)], -1)
im2 = Image.fromarray(ycc, "YCbCr")
print(im2.mode, np.asarray(im2)[20, 20:26])
b = io.BytesIO(); im2.save(b, "JPEG", quality=100, subsampling=2); b.seek(0)
j = Image.open(b); print(j.mode, j.layer)
j.draft("YCbCr", j.size); print(j.mode); out = np.asarray(j)[..., 1].astype(float)
print("decoded", out[20, 20:30]); print("low", low[10, 9:16])
L = low[10].astype(float); y = np.zeros(128)
for i in range(128):
    k = i // 2; nb = k - 1 if i % 2 == 0 else k + 1; nb = min(max(nb, 0), 63); y[i] = .75 * L[k] + .25 * L[nb]
print("fancy row-only", y[20:30])
