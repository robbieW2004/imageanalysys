import os, sys, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.core import distortion as LD
from gui.sherloq_app.tools.various.lens import LensWidget
W, H = 1600, 1200; C = (W / 2, H / 2); SC = np.hypot(W, H) / 2; K = -0.18
flat = np.full((H, W, 3), (200, 190, 180), np.uint8)
for x in range(80, W, 160): cv.line(flat, (x, 0), (x, H), (60, 60, 70), 6)
for y in range(80, H, 160): cv.line(flat, (0, y), (W, y), (60, 60, 70), 6)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# image(p_d) = flat(undistort(p_d))
u = LD.undistort(np.stack([xx, yy], -1), K, C, SC).astype(np.float32)
img = cv.remap(flat, u[..., 0], u[..., 1], cv.INTER_LINEAR)
rng = np.random.default_rng(0)
def edge(a, b, n=7, shift=(0, 0)):
    t = np.linspace(0, 1, n)[:, None]; p = np.array(a, float) + t * (np.array(b, float) - a)
    d = LD.distort(p + shift, K, C, SC) - shift
    return [tuple(q) for q in d + rng.normal(0, 0.7, d.shape)]
w = LensWidget(img); w.resize(1500, 950); w.show()
w.edges = [LD.Edge(edge((80, 100), (80, 1100)), "#1"), LD.Edge(edge((1520, 100), (1520, 1100)), "#2"),
           LD.Edge(edge((100, 80), (1500, 80)), "#3"), LD.Edge(edge((100, 1040), (1500, 1040)), "#4"),
           LD.Edge(edge((1360, 150), (1360, 1050), shift=(-1200, 0)), "#5")]
w.update_results()
for _ in range(20): app.processEvents()
print(w.result.summary()); print([w.list.item(i).text() for i in range(w.list.count())])
w.grab().save(sys.argv[1])
