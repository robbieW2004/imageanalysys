import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); sys.path.insert(0, sys.argv[2]); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from ht_sim import colour_halftone, scan
from gui.sherloq_app.tools.tampering.halftone import HalftoneWidget
src = cv.imread(sys.argv[2] + "/cam/real/Nikon_D40.jpg"); s = 1000 / max(src.shape[:2]); src = cv.resize(src, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
pr = colour_halftone(src, 6.0)
x, y = 380, 420
pr[y:y+180, x:x+200] = src[y:y+180, x:x+200].astype(np.float32) * 0.85 + 20
img = scan(pr, q=92)
cv.imwrite(sys.argv[2] + "/ht_forged.png", img)
w = HalftoneWidget(sys.argv[2] + "/ht_forged.png", img); w.resize(1400, 950); w.show()
t = time.time()
while w.result is None and time.time() - t < 120:
    app.processEvents(); time.sleep(0.05)
for _ in range(20): app.processEvents()
print(w.result.summary())
w.grab().save(sys.argv[1])
w.view_combo.setCurrentIndex(3)
for _ in range(20): app.processEvents()
w.grab().save(sys.argv[1].replace(".png", "_spec.png"))
