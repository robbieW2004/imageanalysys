import io, glob, numpy as np
from PIL import Image
def quantize(rgb, how, colors=256, dither=True):
    im = Image.fromarray(rgb)
    if how == "adaptive":
        p = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors, dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE)
    elif how == "web":
        p = im.convert("P", palette=Image.Palette.WEB, dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE)
    else:
        m = {"median": Image.Quantize.MEDIANCUT, "maxcov": Image.Quantize.MAXCOVERAGE, "octree": Image.Quantize.FASTOCTREE, "liq": Image.Quantize.LIBIMAGEQUANT}[how]
        p = im.quantize(colors=colors, method=m, dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE)
    return p
def roundtrip(p, fmt):
    b = io.BytesIO(); p.save(b, fmt); b.seek(0); return Image.open(b)
def parts(p):
    idx = np.asarray(p); pal = np.asarray(p.getpalette()[: 3 * 256], np.uint8).reshape(-1, 3)
    return idx.copy(), pal.copy()
def make(idx, pal, fmt="PNG"):
    im = Image.fromarray(idx.astype(np.uint8), "P"); im.putpalette(pal.astype(np.uint8).ravel().tolist())
    return roundtrip(im, fmt)
def lum(pal):
    return 0.299 * pal[:, 0] + 0.587 * pal[:, 1] + 0.114 * pal[:, 2]
def ezstego(idx, pal, rate, rng, sequential=False):
    """EzStego style: palette sorted by luminance, bits in the LSB of the sorted position."""
    used = np.unique(idx)
    n = len(pal)
    order = np.argsort(lum(pal), kind="stable")  # sorted position -> index
    rank = np.empty(n, int); rank[order] = np.arange(n)
    flat = idx.ravel().copy()
    k = int(rate * flat.size)
    pos = np.arange(k) if sequential else rng.choice(flat.size, k, replace=False)
    bits = rng.integers(0, 2, k)
    r = rank[flat[pos]]
    r2 = (r & ~1) | bits
    r2 = np.minimum(r2, n - 1)
    flat[pos] = order[r2]
    return flat.reshape(idx.shape)
def shuffle(idx, pal, rng):
    n = len(pal); perm = rng.permutation(n)  # new position of old entry
    newpal = np.zeros_like(pal); newpal[perm] = pal
    return perm[idx], newpal
