import sys, time, numpy as np, cv2 as cv
sys.path[:0] = ["/home/user/imageanalysys", "/home/user/imageanalysys/tests"]
from PySide6.QtWidgets import QApplication
app = QApplication([])
from test_intrinsics import _rotation
from gui.sherloq_app.core.geometry import Segment
from gui.sherloq_app.tools.various.geometry import GeometryWidget
W, H, f = 2400, 1800, 2000.0
crop = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]]); R = _rotation(30, -8, 0)
T = np.array([-1.0, 1.5, 14.0])
def proj(P): q = (K @ (R @ np.asarray(P, float).T + T[:, None])).T; return q[:, :2] / q[:, 2:]
img = np.zeros((H, W, 3), np.uint8); img[:] = (230, 200, 160); img[int(H * 0.55):] = (90, 110, 100)
x0, x1, y0, y1, z0, z1 = -3, 3, -7, 2, -3, 3   # y down: ground at y=2
C = -R.T @ T
segs = {0: [], 1: [], 2: []}
shade = {0: (150, 160, 175), 1: (110, 115, 130)}
for axis, val, sign in ((0, x0, -1), (0, x1, 1), (2, z0, -1), (2, z1, 1)):
    n = np.zeros(3); n[axis] = sign
    pt = np.zeros(3); pt[axis] = val
    if n @ (C - pt) <= 0: continue
    other = 2 - axis   # in-plane horizontal axis
    lo, hi = (x0, x1) if other == 0 else (z0, z1)
    def P(u, y):
        q = np.zeros(3); q[axis] = val; q[other] = u; q[1] = y; return q
    poly = proj([P(lo, y0), P(hi, y0), P(hi, y1), P(lo, y1)])
    cv.fillPoly(img, [np.round(poly).astype(np.int32)], shade[0 if other == 0 else 1], cv.LINE_AA)
    for k, y in enumerate(np.linspace(y0 + 1, y1 - 1.5, 6)):
        a, b = proj([P(lo + 0.5, y), P(hi - 0.5, y)])
        cv.line(img, tuple(map(int, a)), tuple(map(int, b)), (60, 60, 70), 5, cv.LINE_AA)
        if k % 2 == 0: segs[0 if other == 0 else 1].append((a, b))
    for u in (lo, hi):
        a, b = proj([P(u, y0), P(u, y1)])
        if all(np.hypot(*(np.asarray(a) - q)) > 5 for q, _ in segs[2]): segs[2].append((a, b))
img = cv.GaussianBlur(img, (0, 0), 1.0)
w_, h_ = int(W * crop), int(H * crop); img = np.ascontiguousarray(img[:h_, :w_])
w = GeometryWidget(img, None); w.resize(1500, 950); w.show()
rng = np.random.default_rng(0)
for k, ss in segs.items():
    w.segments[k] = [Segment(tuple(a + rng.normal(0, 1, 2)), tuple(b + rng.normal(0, 1, 2)), 3) for a, b in ss]
w.capture.focal_35mm = f / np.hypot(W, H) * 43.267
w.camera_check.setChecked(True)
from PySide6.QtCore import Qt
w.view.fitInView(w.view.scene.sceneRect(), Qt.KeepAspectRatio)
for _ in range(10): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1])
print(w.camera_result.text())
