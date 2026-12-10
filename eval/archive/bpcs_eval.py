import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import stego_bpcs as Q
S = sys.argv[1]; mode = sys.argv[2]; N = int(sys.argv[3])
files = sorted(glob.glob(S + "/cam/real/*.jpg"))
def load(i):
    img = cv.imread(files[i % len(files)]); size = [512, 768, 1024][i % 3]
    s = size / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    if i % 2: img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1)
    if i % 7 == 3: img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return img
rng = np.random.default_rng(2)
if mode == "null":
    out = []
    for i in range(N):
        rep = Q.analyse(load(i)); b = rep.best; out.append((b.share, b.z)); nfl = locals().get("nfl", 0) + rep.flagged
        if rep.flagged: print("FP", i, b.label, round(b.share, 3), round(b.z, 1), b.used, rep.kind)
    o = np.array(out); print("null", N, "flagged", nfl, "z top", np.round(np.sort(o[:, 1])[-6:], 1), "share at top z", np.round(o[np.argsort(o[:, 1])[-6:], 0], 2))
else:
    for frac in [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1.0,0.5,0.25,0.1").split(",")]:
        found = right = text = 0
        for i in range(N):
            img = load(i); k0 = [34, 28, 40, 45][i % 4]; coding = ["gray", "binary"][(i // 4) % 2]
            chans = Q.channels_of(img); cname = "G" if "G" in chans else "Gray"
            ch = chans[cname]
            cap = len(Q.read_stream(ch, coding, k0))
            n = int(cap * frac)
            data = rng.integers(0, 256, n, dtype=np.uint8).tobytes() if i % 2 else (b"Plain text message hidden with BPCS. " * (n // 37 + 1))[:n]
            x = Q.embed(ch, data, k0, coding)
            im = img.copy()
            if im.ndim == 2: im = x
            else: im[..., 1] = x
            rep = Q.analyse(im); b = rep.best
            found += rep.flagged; right += b.flagged and b.k0 == k0 and b.coding == coding; rk = locals().get("rk", 0) + (b.flagged and b.k0 == k0); text += bool(rep.kind) and i % 2 == 0; stat = locals().get("stat", 0) + b.flagged
            if frac < 1.0 and k0 <= 34: lowk = locals().get("lowk", 0) + b.flagged
            if False: print("  miss", i, img.shape, k0, coding, b.label, round(b.share, 2), round(b.z, 1), b.used)
        print(f"alpha0 right {locals().get('rk', 0)}"); rk = 0
        print(f"statistics alone {stat}/{N}, alpha0 0.25 and 0.3 {locals().get('lowk', 0)}/{N // 2}"); stat = 0; lowk = 0
        print(f"frac {frac}: flagged {found}/{N} right alpha0 and coding {right}/{N} text read {text}/{N // 2}")
