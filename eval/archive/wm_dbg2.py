import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
img = cv.imread(files[0]); size = 512
s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
y0, x0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2; img = img[y0:y0 + size, x0:x0 + size].copy()
msg = np.array(W.SDXL_BITS)
m = W.embed(img, msg)
yuv0 = cv.cvtColor(img, cv.COLOR_BGR2YUV); yuv1 = cv.cvtColor(m, cv.COLOR_BGR2YUV)
u0 = yuv0[..., 1].astype(float); print("U range", u0.min(), u0.max())
d = yuv1[..., 1].astype(int) - yuv0[..., 1].astype(int); print("U change pct", np.percentile(np.abs(d), [50, 90, 99, 100]))
# U of the marked image directly (before BGR) vs after
v = W.block_votes(m); idx = np.arange(len(v)) % 48
wrong = v != msg[idx]
print("vote error rate", wrong.mean())
H = int(np.sqrt(len(v))); wm = wrong.reshape(H, -1)
print("error rate by row band", [round(float(wm[k:k+16].mean()), 2) for k in range(0, H, 16)])
print("clip share in img", ((img == 0) | (img == 255)).any(2).mean(), "in marked", ((m == 0) | (m == 255)).any(2).mean())
mv = np.bincount(idx, weights=v, minlength=48) / np.bincount(idx, minlength=48)
print("mean vote where bit=1", np.round(mv[msg == 1], 2))
print("mean vote where bit=0", np.round(mv[msg == 0], 2))
