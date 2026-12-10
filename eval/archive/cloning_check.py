import os, sys, traceback
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
errors = []
sys.excepthook = lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb)))
import cv2 as cv, numpy as np
import skimage.data as d
from gui.sherloq_app.tools.tampering.cloning import CloningWidget
from gui.sherloq_app.bench import forge
img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
out, mask, _ = forge.copy_move(img, np.random.default_rng(1))
for algo in range(3):
    w = CloningWidget(out)
    w.detector_combo.setCurrentIndex(algo)
    w.process()
    app.processEvents()
    print(algo, w.status_label.text()[:160])
print("errors", len(errors)); [print(e[-600:]) for e in errors]
