import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import skimage.data as d
from gui.sherloq_app.tools.evidence.blind import BlindSpotWidget
from gui.sherloq_app.bench import forge
img = forge.jpeg(cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR), 90)
w = BlindSpotWidget(img)
w.edit_combo.setCurrentIndex(w.edit_combo.findData(sys.argv[2] if len(sys.argv) > 2 else "recompress"))
t = time.time(); w._run()
while w.worker.isRunning(): app.processEvents(); time.sleep(0.05)
app.processEvents(); print("elapsed %.1fs" % (time.time() - t))
for r in range(w.table.rowCount()): print("  ", w.table.item(r, 0).text(), w.table.item(r, 1).text())
print(w.summary.text())
w.resize(1300, 750); w.show(); app.processEvents(); w.view.zoom_fit(); app.processEvents()
w.grab().save(os.path.join(sys.argv[1], "blind_spots.png"))
