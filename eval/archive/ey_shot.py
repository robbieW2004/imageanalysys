import sys, time, numpy as np, cv2 as cv
sys.path[:0] = ["/home/user/imageanalysys", "/home/user/imageanalysys/tests"]
from PySide6.QtWidgets import QApplication
app = QApplication([])
from test_eyes import _eye
from gui.sherloq_app.tools.various.eyes import EyesWidget
img = np.full((300, 700, 3), (170, 190, 220), np.uint8)
L = [0.8, 0.6, 1.2]
specs = [((150, 150), L, (0, 0, 1)), ((260, 150), L, (0, 0, 1)), ((440, 150), L, (0.5, 0.1, 1)), ((560, 150), [-0.9, 0.4, 1.0], (0, 0, 1))]
eyes = [_eye(c, l, gaze=g, scale=7, n=10, seed=k) for k, (c, l, g) in enumerate(specs)]
for e in eyes:
    pts = np.array(e.limbus, np.float32)
    (cx, cy), (w, h), a = cv.fitEllipse(pts)
    cv.ellipse(img, ((cx, cy), (w * 1.9, h * 1.1), a), (245, 245, 245), -1)
    cv.ellipse(img, ((cx, cy), (w, h), a), (60, 90, 40), -1)
    cv.circle(img, (int(cx), int(cy)), int(min(w, h) / 4), (10, 10, 10), -1)
    cv.circle(img, tuple(int(v) for v in e.highlight), 4, (255, 255, 255), -1)
w = EyesWidget(img); w.resize(1300, 500); w.show()
w.add_button.setChecked(True)
for e in eyes:
    for p in e.limbus[::1]: w._on_click(*p)
    w._finish(); w._on_click(*e.highlight)
for _ in range(10): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1] + "/ey_widget.png")
print(w.result.text()); print([w.list.item(i).text() for i in range(w.list.count())])
