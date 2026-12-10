import sys, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import chroma as C
rng = np.random.default_rng(0)
L = cv.GaussianBlur(rng.normal(0, 30, (101, 101)), (0, 0), 1.0)
U = C._upsampler(200, "fancy", 0)
c = (U @ L @ U.T).astype(np.float32)
e, o = C.polyphase("fancy"); print(np.round(e, 3)); print(np.round(o, 3))
for ph in C._phases(True):
    r = C.residual(c, "fancy", True, ph)[20:-20, 20:-20]
    print(ph, np.sqrt((r ** 2).mean()))
