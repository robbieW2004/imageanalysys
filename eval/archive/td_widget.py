import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.stego.trackdots import TrackingDotsWidget
fn = sys.argv[1]; img = cv.imread(fn)
w = TrackingDotsWidget(fn, img)
t = time.time()
while w.result is None and time.time() - t < 60:
    app.processEvents(); time.sleep(0.05)
for v in range(3): w.view_combo.setCurrentIndex(v); app.processEvents()
print(w.dpi_spin.value(), w.summary.text()[:700])
from gui.sherloq_app.tools.stego.trackdots import tile_view
if w.result.tile is not None: cv.imwrite(sys.argv[2], tile_view(w.result))
