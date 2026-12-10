import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def resid(u):
    h, w = u.shape; u = u[: h // 4 * 4, : w // 4 * 4]
    ll = (u[0::2, 0::2] + u[0::2, 1::2] + u[1::2, 0::2] + u[1::2, 1::2]) / 2
    H, Wd = ll.shape[0] // 4, ll.shape[1] // 4
    b = ll[: H * 4, : Wd * 4].reshape(H, 4, Wd, 4).transpose(0, 2, 1, 3).reshape(H * Wd, 16)
    pos = np.argmax(np.abs(b[:, 1:]), axis=1) + 1
    r = np.mod(np.abs(b[np.arange(len(b)), pos]), 36)
    near = np.minimum(np.abs(r - 9), np.abs(r - 27))
    return (near < 2).mean()  # clean: 8/36 = 0.222
for kind in ("clean", "marked"):
    out = []
    for i in range(30):
        img = cv.imread(files[i % len(files)]); size = [512, 768, 1024][i % 3]
        s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
        y0, x0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2; img = img[y0:y0 + size, x0:x0 + size].copy()
        if kind == "marked": img = W.embed(img, [W.SDXL_BITS, W.SD1_BITS][i % 2])
        for cy, cx, q in ((3, 5, 0), (8, 16, 0), (3, 5, 95)):
            x = img[cy:, cx:]
            if q: x = cv.imdecode(cv.imencode(".jpg", x, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
            u = W.u_plane(x); oy, ox = (8 - cy % 8) % 8, (8 - cx % 8) % 8
            g = np.array([[resid(u[a:, b:]) for b in range(8)] for a in range(8)])
            al = g[oy, ox]; oth = np.delete(g.ravel(), oy * 8 + ox); md = np.median(oth)
            gm = g.ravel(); k = gm.argmax(); o2 = np.delete(gm, k)
            out.append((cy, q, al - md, gm[k] - np.median(o2)))
    o = np.array(out, float)
    for cy, q in ((3, 0), (8, 0), (3, 95)):
        m = (o[:, 0] == cy) & (o[:, 1] == q)
        print(kind, cy, q, "aligned minus median", np.round(np.percentile(o[m, 2], [0, 50, 100]), 3), "max minus median", np.round(np.percentile(o[m, 3], [0, 50, 100]), 3))
