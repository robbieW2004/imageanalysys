import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
N = int(sys.argv[2])
def jpg(x, q): return cv.imdecode(cv.imencode(".jpg", x, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
attacks = {"png": lambda x: x, "jpeg95": lambda x: jpg(x, 95), "jpeg90": lambda x: jpg(x, 90), "jpeg75": lambda x: jpg(x, 75),
           "crop8": lambda x: x[8:, 16:], "crop3": lambda x: x[3:, 5:], "resize0.9": lambda x: cv.resize(x, None, fx=0.9, fy=0.9, interpolation=cv.INTER_AREA)}
st = {}
for i in range(N):
    img = cv.imread(files[i % len(files)])
    size = [512, 768, 1024][i % 3]
    s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    y0, x0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2
    img = img[y0:y0 + size, x0:x0 + size].copy()
    msg = [W.SDXL_BITS, W.SD1_BITS, list(np.random.default_rng(i).integers(0, 2, 32))][i % 3]
    marked = W.embed(img, msg)
    for name, f in attacks.items():
        c = W.analyse(f(img)); r = W.analyse(f(marked))
        k = st.setdefault(name, [0, 0, 0, 0])
        k[0] += c.found; k[1] += r.found
        k[2] += bool(r.found and r.length == len(msg) and np.array_equal(r.bits, np.array(msg)))
        k[3] += (r.match is not None or r.cropped is not None) if i % 3 < 2 else 0
    if i < 3: print(i, size, len(msg), r.summary()[:200], "| clean:", c.summary()[:120])
    psnr = cv.PSNR(img, marked)
    st.setdefault("psnr", []).append(psnr)
for name, (fc, fm, ok, kn) in ((k, v) for k, v in st.items() if k != "psnr"):
    print(f"{name:10s} clean flagged {fc}/{N}  marked found {fm}/{N}  exact message {ok}/{N}  known generator named {kn}/{N - N // 3}")
print("PSNR of marking", np.round(np.median(st["psnr"]), 1))
