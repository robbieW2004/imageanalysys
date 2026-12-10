import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.stego.palette import PaletteWidget
from PIL import Image
fn = sys.argv[1]
img = cv.cvtColor(np.asarray(Image.open(fn).convert("RGB")), cv.COLOR_RGB2BGR)
w = PaletteWidget(fn, img)
t = time.time()
while w.report is None and time.time() - t < 60:
    app.processEvents(); time.sleep(0.05)
print("orders", w.order_combo.count(), "rows", w.table.rowCount())
for o in range(w.order_combo.count()):
    for v in range(3):
        w.order_combo.setCurrentIndex(o); w.view_combo.setCurrentIndex(v); app.processEvents()
if w.table.rowCount():
    w.table.selectRow(0); app.processEvents(); print(w.dump.toPlainText()[:200])
print(w.summary.text()[:600])
