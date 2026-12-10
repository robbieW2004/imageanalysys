import sys, glob, numpy as np, cv2 as cv
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
B = 8; MAXB = 2 * B * (B - 1)
def cgc(x): return x ^ (x >> 1)
def planes_blocks(ch):
    h, w = ch.shape[0] // B * B, ch.shape[1] // B * B
    g = cgc(ch[:h, :w].astype(np.uint8))
    out = []
    for b in range(8):
        p = ((g >> b) & 1).astype(np.int8)
        blk = p.reshape(h // B, B, w // B, B).transpose(0, 2, 1, 3).reshape(-1, B, B)
        out.append(blk)
    return out
def complexity(blk):
    return (np.abs(np.diff(blk, axis=1)).sum((1, 2)) + np.abs(np.diff(blk, axis=2)).sum((1, 2))) / MAXB
def embed(ch, frac, a0, rng):
    h, w = ch.shape[0] // B * B, ch.shape[1] // B * B
    g = cgc(ch[:h, :w].astype(np.uint8)).astype(np.uint8)
    chk = (np.indices((B, B)).sum(0) % 2).astype(np.int8)
    for b in range(8):
        p = ((g >> b) & 1).astype(np.int8)
        blk = p.reshape(h // B, B, w // B, B).transpose(0, 2, 1, 3).reshape(-1, B, B).copy()
        c = complexity(blk); sel = np.flatnonzero(c >= a0)
        sel = sel[rng.random(len(sel)) < frac] if frac < 1 else sel
        m = rng.integers(0, 2, (len(sel), B, B)).astype(np.int8)
        cm = complexity(m); m[cm < a0] ^= chk
        blk[sel] = m
        p = blk.reshape(h // B, w // B, B, B).transpose(0, 2, 1, 3).reshape(h, w)
        g = (g & ~np.uint8(1 << b)) | (p.astype(np.uint8) << b)
    # inverse gray code
    x = g.copy(); s = g >> 1
    while s.any(): x ^= s; s >>= 1
    out = ch.copy(); out[:h, :w] = x; return out
rng = np.random.default_rng(0)
for i, f in enumerate(files[:6]):
    img = cv.imread(f); s = 768 / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    g = img[..., 1]
    for name, x in (("clean", g), ("bpcs a0=0.3 full", embed(g, 1.0, 0.3, rng)), ("bpcs 0.3 10%", embed(g, 0.1, 0.3, rng))):
        pb = planes_blocks(x)
        row = []
        for b in range(8):
            c = complexity(pb[b]); hist = np.histogram(c, bins=20, range=(0, 1))[0] / len(c)
            row.append(f"{b}:{(c >= 0.3).mean():.2f}/{(np.abs(c - 0.5) < 0.1).mean():.2f}/{((c >= 0.3) & (c < 0.38)).mean():.3f}")
        print(i, name.ljust(18), " ".join(row))
