import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
def allz(u, ref):
    ref = np.asarray(ref, float); L = len(ref); r = ref - ref.mean(); out = []
    for oy in range(8):
        for ox in range(8):
            g = W.block_votes(u[oy:, ox:], grid=True).astype(float); H, Wd = g.shape; p = g.mean(); c = g - p
            f = np.zeros((H, L)); np.add.at(f, (np.repeat(np.arange(H), Wd), np.tile(np.arange(Wd) % L, H)), c.ravel())
            corr = np.real(np.fft.ifft(np.conj(np.fft.fft(f, axis=1)) * np.fft.fft(r)[None], axis=1))
            rows = np.arange(H)[:, None]
            for d in range(L):
                tot = corr[rows, (np.arange(L)[None] + rows * d) % L].sum(0)
                out.append(tot / np.sqrt(H * Wd * p * (1 - p) * (r ** 2).mean()))
    z = np.concatenate(out); med = np.median(z); mad = 1.4826 * np.median(np.abs(z - med))
    return z.max(), (z.max() - med) / mad
for kind in ("clean", "marked"):
    res = []
    for i in range(20):
        img = cv.imread(files[(i * 7) % len(files)]); size = [512, 768, 1024][i % 3]
        s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)[:size, :size].copy()
        ref = [W.SDXL_BITS, W.SD1_BITS][i % 2]
        if kind == "marked": img = W.embed(img, ref)
        img = img[5:, 3:]
        if i % 3 == 0: img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 95])[1], 1)
        res.append(allz(W.u_plane(img), ref))
    res = np.array(res); print(kind, "zmax", np.round(np.sort(res[:, 0]), 1), "\n   peak/sd", np.round(np.sort(res[:, 1]), 1))
