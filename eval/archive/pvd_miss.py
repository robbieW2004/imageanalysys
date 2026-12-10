import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import stego_pvd as P
S = sys.argv[1]; mode = sys.argv[2]; N = int(sys.argv[3])
files = sorted(glob.glob(S + "/cam/real/*.jpg"))
def load(i):
    img = cv.imread(files[i % len(files)]); size = [512, 768, 1024][i % 3]
    s = size / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    if i % 2: img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1)
    if i % 7 == 3: img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return img
rng = np.random.default_rng(1)
if mode == "null":
    zs, rs, fl = [], [], 0
    for i in range(N):
        rep = P.analyse(load(i)); b = rep.best; zs.append(b.z); rs.append(b.rate); fl += rep.flagged
        if rep.flagged: print("FP", i, b.label, round(b.rate, 3), round(b.z, 1))
    print("null", N, "flagged", fl, "z top", np.round(np.sort(zs)[-6:], 1), "rate top", np.round(np.sort(rs)[-6:], 3))
else:
    combos = [("G", "rows", "wide"), ("RGB", "rows", "wide"), ("B", "columns", "narrow"), ("R", "rows", "narrow")]
    for frac in (1.0,):
        found = text = right = 0
        for i in range(N):
            img = load(i); ch, order, table = combos[i % 4]
            if img.ndim == 2: ch = "Gray"
            seqch = "G" if ch == "RGB" else ch
            planes = P.channels_of(img); seq = P.sequence(planes[seqch if seqch in planes else "Gray"], order)[0]
            cap = len(P.read_sequence(seq, table)) * (3 if ch == "RGB" else 1)
            n = max(64, int(cap * frac))
            if i % 2: data = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
            else: data = (b"Secret report text, plain ASCII. " * (n // 33 + 1))[:n]
            rep = P.analyse(P.embed(img, data, ch, order, table)); b = rep.best
            found += rep.flagged; text += bool(rep.kind) and i % 2 == 0
            if not rep.flagged or (i % 2 == 0 and not rep.kind): print("MISS", i, img.shape, ch, order, table, b.label, round(b.rate, 3), round(b.z, 1), rep.kind)
            right += rep.flagged and b.table == table and b.order == order and b.channel in (ch, "Gray")
        print(f"frac {frac:5}: flagged {found}/{N}  right layout {right}/{N}  text read {text}/{N // 2}")
