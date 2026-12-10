import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); sys.path.insert(0, sys.argv[2]); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from tl_doc import layout, render, camera
from gui.sherloq_app.tools.tampering.textlines import TextLinesWidget
L = layout(4)
img = camera(render(L, 40, "shift", 1.5), 4)
w = TextLinesWidget(img); w.resize(1500, 950); w.show()
t = time.time()
while w.result is None and time.time() - t < 60:
    app.processEvents(); time.sleep(0.05)
w.colour_combo.setCurrentIndex(1)
if w.list.count(): w.list.setCurrentRow(0)
for _ in range(20): app.processEvents()
print(w.result.summary(), [w.list.item(i).text() for i in range(w.list.count())])
w.grab().save(sys.argv[1])
