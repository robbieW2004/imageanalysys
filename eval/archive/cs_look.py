import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, sys.argv[1])
from cs_proto import resid
from cs_gen import load, forge, save
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def maps(rgb, B=32):
    rgb = rgb.astype(np.float64); R, G, Bc = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    out = []
    cs = [-0.168736 * R - 0.331264 * G + 0.5 * Bc, 0.5 * R - 0.418688 * G - 0.081312 * Bc]
    best = min(((py, px) for py in (0, 1) for px in (0, 1)), key=lambda p: (resid(cs[0][:256, :256], "fancy", p)[8:-8, 8:-8] ** 2).mean())
    for c in (-0.168736 * R - 0.331264 * G + 0.5 * Bc, 0.5 * R - 0.418688 * G - 0.081312 * Bc):
        r = resid(c, "fancy", best)
        hp = c - cv.blur(c, (3, 3))
        out.append((r ** 2, hp ** 2))
    r2 = out[0][0] + out[1][0]; d2 = out[0][1] + out[1][1]
    H, W = r2.shape; h, w = H // B, W // B
    rb = np.sqrt(r2[:h*B, :w*B].reshape(h, B, w, B).mean((1, 3))); db = np.sqrt(d2[:h*B, :w*B].reshape(h, B, w, B).mean((1, 3)))
    return rb, db
for i, kind in enumerate(("scaled", "shifted", "text", "clone")):
    rng = np.random.default_rng(i)
    base = load(files[i * 7 + 3], rng) ; rng2 = np.random.default_rng(100 + i)
    base = base[: base.shape[0] // 2 * 2]; 
    donor = load(files[i * 7 + 5], rng2)
    # keep base phase: crop offsets random so pick even crop
    img, (x, y, n, _) = forge(base, donor, kind, rng)
    for mode in ("png", "q95"):
        im = save(img, "png") if mode == "png" else save(img, "jpg", 95)
        rb, db = maps(im)
        ins = np.zeros_like(rb, bool); ins[(y + 8) // 32:(y + n - 8) // 32, (x + 8) // 32:(x + n - 8) // 32] = True
        print(kind, mode, "inside r", np.round(rb[ins], 2)[:9], "d", np.round(db[ins], 2)[:9])
        print("     outside r pct", np.percentile(rb[~ins], [50, 90, 99, 100]).round(2), "ratio r/d outside pct", np.percentile(rb[~ins] / (db[~ins] + .1), [50, 99, 100]).round(2), "inside", np.round(rb[ins] / (db[ins] + .1), 2)[:9])
