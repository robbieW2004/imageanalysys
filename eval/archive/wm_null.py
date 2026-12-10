import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
zs = []; zc = []
for i in range(int(sys.argv[2])):
    img = cv.imread(files[(i * 7) % len(files)]); size = [512, 768, 1024][i % 3]
    s = size / min(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    img = img[:size, :size]
    if i % 2: img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1)
    u = W.u_plane(img); v = W.block_votes(u)
    for ref in W.KNOWN.values():
        zs.append(W.match_z(v, ref)); zc.append(W.match_cropped(u, ref)[0])
    # also marked-then-cropped strength
print("aligned z max", np.round(max(zs), 1), "pct99", np.round(np.percentile(zs, 99), 1))
print("crop z", np.round(np.sort(zc)[-8:], 1), "median", np.round(np.median(zc), 1))
