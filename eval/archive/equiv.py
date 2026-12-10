import sys, os, numpy as np, cv2 as cv, pywt, time
sys.path.insert(0, os.getcwd())
import skimage.data as d
from gui.sherloq_app.core import forensics as F
from gui.sherloq_app.core.jpeg import compress_jpg
img = cv.cvtColor(d.coffee(), cv.COLOR_RGB2BGR)
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# ELA (original non linear branch)
orig = img.astype(np.float32) / 255; comp = compress_jpg(img, 75)
ref = cv.sqrt(cv.absdiff(orig, comp.astype(np.float32) / 255))
print("ela", np.abs(ref - F.ela_sqrt_difference(img, comp)).max())

# wavelet noise (original loop)
y = np.double(gray); bs = 8
cA1, (cH, cV, cD) = pywt.dwt2(y, 'db8')
cD = cD[:cD.shape[0] // bs * bs, :cD.shape[1] // bs * bs]
block = np.zeros((cD.shape[0] // bs, cD.shape[1] // bs, bs ** 2))
for ii in range(0, cD.shape[0] - bs + 1, bs):
    for jj in range(0, cD.shape[1] - bs + 1, bs):
        block[ii // bs, jj // bs, :] = cD[ii:ii+bs, jj:jj+bs].flatten()
ref = np.median(np.abs(block), axis=2) / 0.6745
print("wavelet", np.abs(ref - F.wavelet_noise_map(gray, 8)).max())

# ghost (original loop), compare interior blocks only (original leaves last row/col zero)
original = np.double(img); ydim, xdim, zdim = original.shape; qs = list(range(50, 91, 5)); A = 16
gm = np.zeros((ydim, xdim, len(qs)))
for i, q in enumerate(qs):
    r = np.double(cv.imdecode(np.frombuffer(cv.imencode(".jpg", original, [int(cv.IMWRITE_JPEG_QUALITY), q])[1].tobytes(), np.byte), cv.IMREAD_ANYCOLOR))
    for z in range(zdim):
        gm[:, :, i] += np.square(original[:, :, z] - r[:, :, z])
    gm[:, :, i] /= zdim
blkE = np.zeros((ydim // A, xdim // A, len(qs)))
for c in range(len(qs)):
    cy = 0
    for yy in range(0, ydim - A, A):
        cx = 0
        for xx in range(0, xdim - A, A):
            blkE[cy, cx, c] = np.mean(gm[yy:yy+A, xx:xx+A, c]); cx += 1
        cy += 1
mn, mx = blkE.min(axis=2), blkE.max(axis=2)
with np.errstate(invalid="ignore"):
    for c in range(len(qs)): blkE[:, :, c] = (blkE[:, :, c] - mn) / (mx - mn)
new = F.ghost_blocks(img, qs)
print("ghost interior", np.nanmax(np.abs(blkE[:-1, :-1] - new[:-1, :-1])), "| original last row nan:", np.isnan(blkE[-1]).all(), "| new last row finite:", np.isfinite(new[-1]).all())

# minmax (original per pixel loop) on gray and on float magnitude
def ref_minmax(im):
    k = 3; b = 1; shape = (im.shape[0] - 2, im.shape[1] - 2, 3, 3)
    patches = np.lib.stride_tricks.as_strided(im, shape=shape, strides=2 * im.strides).reshape((-1, 3, 3))
    mask = np.full((3, 3), 255, np.uint8); mask[1, 1] = 0
    out = []
    for p in patches:
        mn, mx, _, _ = cv.minMaxLoc(p, mask); c = p[1, 1]
        out.append(-1 if c < mn else (1 if c > mx else 0))
    out = cv.copyMakeBorder(np.array(out).reshape(shape[:-2]), 1, 1, 1, 1, cv.BORDER_CONSTANT)
    return out == -1, out == 1
small = gray[:200, :300]
mag = np.sqrt(np.sum(img[:200, :300].astype(np.float64) ** 2, axis=2))
chan = img[:200, :300, 1]
for name, im in (("gray", small), ("magnitude", mag), ("channel", np.ascontiguousarray(chan))):
    t = time.time(); rl, rh = ref_minmax(im); t1 = time.time() - t
    t = time.time(); nl, nh = F.minmax_extrema(im); t2 = time.time() - t
    print("minmax", name, (rl == nl).all() and (rh == nh).all(), f"loop {t1:.2f}s vs {t2*1000:.1f}ms")
nl, nh = F.minmax_extrema(img[:200, :300, 1]); print("minmax non contiguous view", (nl == F.minmax_extrema(chan)[0]).all())
