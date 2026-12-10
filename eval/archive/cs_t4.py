import sys, glob, numpy as np, cv2 as cv
from PIL import Image
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import chroma as C
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for f in files[:60:6]:
    im = np.asarray(Image.open(f).convert("RGB"))[..., ::-1]
    cb, cr, clip = C.ycc(im)
    w = (~clip).astype(np.float32)
    E = {}
    v = Image.open(f).layer[0][2] == 2
    for ph in C._phases(v):
        e = C.residual(cb, "fancy", v, ph) ** 2 + C.residual(cr, "fancy", v, ph) ** 2
        s, n = C._block_mean(e, w, 16); E[ph] = np.sqrt(s / np.maximum(n, 1) / 2)
    st = np.stack(list(E.values())); mn = st.min(0); mx = st.max(0)
    ok = (C._block_mean(w, np.ones_like(w), 16)[0] > 128)
    out = []
    for lo in (0.25, 0.5, 1, 2, 4):
        sel = ok & (mx > lo) & (mx < 2 * lo)
        if sel.sum() > 10:
            k = np.argmin(st[:, sel].sum(1))
            out.append((lo, int(sel.sum()), list(E)[k], round(float(np.median(st[k, sel] / mx[sel])), 2)))
    print(f.split("/")[-1][:22], Image.open(f).layer[0], out)
