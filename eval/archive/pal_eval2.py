import sys, glob, io, numpy as np, tempfile, os
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/home/user/imageanalysys")
from pal_gen import *
from gui.sherloq_app.core import stego_palette as P
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
N = int(sys.argv[2])
tmp = tempfile.mkdtemp()
def embed(idx, pal, rate, rng, order):
    n = len(pal); rank = np.empty(n, int); rank[order] = np.arange(n)
    flat = idx.ravel().copy(); k = int(rate * flat.size)
    pos = rng.choice(flat.size, k, replace=False); bits = rng.integers(0, 2, k)
    r2 = np.minimum((rank[flat[pos]] & ~1) | bits, n - 1); flat[pos] = order[r2]
    return flat.reshape(idx.shape)
def write(idx, pal, fmt, name):
    im = Image.fromarray(idx.astype(np.uint8), "P"); im.putpalette(pal.astype(np.uint8).ravel().tolist())
    p = os.path.join(tmp, name + "." + fmt.lower()); im.save(p, fmt); return p
st = {}
for i in range(N):
    rng = np.random.default_rng(i)
    rgb = np.asarray(Image.open(files[i % len(files)]).convert("RGB").reduce(int(rng.integers(3, 6))))
    how = ["adaptive", "maxcov", "octree", "web"][i % 4]; dither = bool(i % 3)
    colors = [256, 128, 64][i % 3] if how != "web" else 256
    idx, pal = parts(quantize(rgb, how, colors, dither))
    pal = pal[: max(idx.max() + 1, colors if how != "web" else 216)]
    fmt = "GIF" if i % 2 else "PNG"
    def run(x, p_, tag):
        r = P.analyse(write(x, p_, fmt, f"{i}{tag}"))
        rates = {o.name: round(o.rate, 2) for o in r.orders}
        return r, rates
    r, rates = run(idx, pal, "c"); s = st.setdefault("clean", [0, 0, []]); s[0] += bool(r.flagged); s[1] += 1; s[2].append(max(rates.values())); 
    st.setdefault("random order clean", [0, 0, []]); st["random order clean"][0] += r.random_order; st["random order clean"][1] += 1
    print("clean", i, how, dither, colors, [(o.name, round(o.spa, 2), round(o.rs, 2), round(o.sequential, 2)) for o in r.orders])
    for oname, ofun in (("lum", P.luminance_order), ("path", P.path_order), ("index", lambda p_: np.arange(len(p_)))):
        for rate in (0.1, 0.25, 0.5, 1.0):
            x = embed(idx, pal, rate, rng, ofun(pal))
            r, rates = run(x, pal, f"{oname}{rate}")
            if rate == 1.0 and not r.flagged: print("MISS", i, how, dither, colors, oname, [(o.name, round(o.spa, 2), round(o.rs, 2), round(o.sequential, 2)) for o in r.orders])
            s = st.setdefault(f"{oname} {rate}", [0, 0, []]); s[0] += bool(r.flagged); s[1] += 1; s[2].append(max(rates.values()))
    x, p2 = shuffle(idx, pal, rng)
    r, _ = run(x, p2, "shuf"); s = st.setdefault("shuffled palette: random order", [0, 0, []]); s[0] += r.random_order; s[1] += 1
    # text hidden in unused entries
    p3 = pal.copy(); used = np.unique(idx); un = [k for k in range(len(p3)) if k not in set(used.tolist())]
    msg = b"secret meeting at noon"
    if len(un) * 3 >= len(msg):
        b = np.frombuffer(msg.ljust(len(un) * 3, b"\0")[: len(un) * 3], np.uint8).reshape(-1, 3); p3[un] = b
        r, _ = run(idx, p3, "txt"); s = st.setdefault("text in unused entries", [0, 0, []]); s[0] += bool(r.text); s[1] += 1
for k, (a, n, v) in st.items():
    print(f"{k:32s} {a}/{n}", ("max rate med %.2f min %.2f max %.2f" % (np.median(v), min(v), max(v))) if v else "")
