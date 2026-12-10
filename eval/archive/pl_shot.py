import sys, time, numpy as np, cv2 as cv
sys.path[:0] = ["/home/user/imageanalysys", "/home/user/imageanalysys/tests"]
from PySide6.QtWidgets import QApplication
app = QApplication([])
import test_plane as T
from gui.sherloq_app.core import plane as P
from gui.sherloq_app.tools.various.plane import PlaneWidget
W, H = T.W, T.H
img = np.zeros((H, W, 3), np.uint8); img[:] = (200, 170, 140); img[H // 2:] = (80, 100, 90)
board = np.full((800, 1200, 3), (30, 120, 30), np.uint8)
cv.rectangle(board, (20, 20), (1180, 780), (255, 255, 255), 12)
cv.putText(board, "CITY PARK", (150, 300), cv.FONT_HERSHEY_DUPLEX, 4.5, (255, 255, 255), 14, cv.LINE_AA)
cv.putText(board, "OPEN 8-20", (200, 560), cv.FONT_HERSHEY_DUPLEX, 4.0, (255, 255, 255), 12, cv.LINE_AA)
def paste(src, Hm):
    warped = cv.warpPerspective(src, Hm, (W, H)); m = cv.warpPerspective(np.full(src.shape[:2], 255, np.uint8), Hm, (W, H)) > 128
    img[m] = warped[m]
paste(board, P.homography(np.array([[0, 0], [1200, 0], [1200, 800], [0, 800]], float), T._project(T.SIGN)))
# a pasted label "CLOSED" with the wrong perspective (plane turned by 12 degrees)
label = np.full((150, 600, 3), (0, 0, 200), np.uint8); cv.putText(label, "CLOSED", (40, 115), cv.FONT_HERSHEY_DUPLEX, 3.2, (255, 255, 255), 9, cv.LINE_AA)
box = np.array([[0.3, 0.6], [0.9, 0.6], [0.9, 0.75], [0.3, 0.75]]); c = box.mean(0)
q = T._project(box - c, T.R @ T._rot(12), T.R @ np.r_[c, 0] + T.T)
paste(label, P.homography(np.array([[0, 0], [600, 0], [600, 150], [0, 150]], float), q))
img = cv.GaussianBlur(img, (0, 0), 0.8)
w = PlaneWidget(None, img); w.resize(1700, 900); w.show()
rng = np.random.default_rng(1)
w.width_spin.setValue(1.2); w.height_spin.setValue(0.8)
w.mode_rect.setChecked(True)
for p in T._project(T.SIGN) + rng.normal(0, 0.7, (4, 2)): w._on_click(*p)
w.mode_measure.setChecked(True)
for p in T._project(np.array([[0.125, 0.3], [0.96, 0.3]])): w._on_click(*p)
w.mode_check.setChecked(True)
for p in T._project(np.array([[0.1, 0.1], [1.1, 0.1], [1.1, 0.7], [0.1, 0.7]])) + rng.normal(0, 0.7, (4, 2)): w._on_click(*p)
for p in q + rng.normal(0, 0.7, (4, 2)): w._on_click(*p)
w.mode_check.setChecked(False)
for _ in range(10): app.processEvents(); time.sleep(0.05)
w.view.zoom_fit(); w.rect_view.zoom_fit()
for _ in range(5): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1])
print(w.result.text()); print([w.list.item(i).text() for i in range(w.list.count())])
