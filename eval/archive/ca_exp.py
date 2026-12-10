import sys, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from ca_lib import scene, aberrate
from gui.sherloq_app.core import chromatic as C
np.set_printoptions(precision=1, linewidth=220, suppress=True)
img = aberrate(scene(1))
t = time.perf_counter(); m = C.analyse(img, 64); print("time", round(time.perf_counter() - t, 2))
print(m.summary()); print("expected k red", 1 / 1.002 - 1, "blue", 1 / 0.998 - 1)
print("z max authentic", np.nanmax(m.z), "share z>4", np.nanmean(m.z > 4))
# copy move: region from the left edge pasted near the centre
f = img.copy(); f[300:460, 450:620] = img[300:460, 20:190]
m = C.analyse(f, 64)
print("copy-move z map:\n", m.z)
# splice from another photo whose lens centre differed
d = aberrate(scene(2), 1.003, 0.997, centre=(200, 150))
f = img.copy(); f[64:320, 640:960] = d[64:320, 640:960]
m = C.analyse(f, 64); print("splice z map:\n", m.z); print(m.summary())
none = np.clip(scene(1), 0, 255).astype(np.uint8)
print("no CA:", C.analyse(none, 64).summary())
