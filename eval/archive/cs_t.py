import sys, glob, io, numpy as np, cv2 as cv
from PIL import Image, features
sys.path.insert(0, sys.argv[1])
from cs_proto import resid, up_matrix
print(features.version("jpg"), features.check_feature("libjpeg_turbo"))
f = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))[40]
im = Image.open(f).convert("RGB").crop((0, 0, 512, 512))
b = io.BytesIO(); im.save(b, "JPEG", quality=100, subsampling=2); b.seek(0)
j = Image.open(b); j.draft("YCbCr", j.size); a = np.asarray(j).astype(float)
c = a[..., 1]
print("detail", np.sqrt(((c - cv.blur(c, (3, 3))) ** 2).mean()))
for kind in ("nearest", "fancy", "linear"):
    print(kind, [round(float(np.sqrt((resid(c, kind, (py, px))[8:-8, 8:-8] ** 2).mean())), 3) for py in (0, 1) for px in (0, 1)])
# 1D check: row-wise only, which horizontal filter? fit 2x upsample filter taps by least squares
# Model: even output pixels y[2k] = sum_t a_t L[k+t] ; L unknown... instead check annihilation on synthetic: encode an image whose chroma is constant per 2x2 block
rng = np.random.default_rng(0)
low = rng.integers(60, 200, (64, 64)).astype(np.uint8)
ycc = np.stack([np.full((128, 128), 128, np.uint8), cv.resize(low, (128, 128), interpolation=cv.INTER_NEAREST), np.full((128, 128), 128, np.uint8)], -1)
im2 = Image.fromarray(ycc, "YCbCr")
b = io.BytesIO(); im2.save(b, "JPEG", quality=100, subsampling=2); b.seek(0)
j = Image.open(b); j.draft("YCbCr", j.size); out = np.asarray(j)[..., 1].astype(float)
L = low.astype(float)
print("row 10 decoded", out[20, 20:30], "low", L[10, 10:15])
