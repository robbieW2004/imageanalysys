import os, sys, traceback
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication, QMessageBox, QTableWidget
app = QApplication([])
errors = []
import atexit; sys.excepthook = lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb))); atexit.register(lambda: [print("ERR", e[-900:]) for e in errors])
for name in ("critical", "warning", "information"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
import cv2 as cv, numpy as np, skimage.data as d
import gui.sherloq_app.tools.inspection.comparison as C
img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)[:256, :256].copy()
ref = cv.GaussianBlur(img, (3, 3), 0)
C.load_image = lambda parent: ("ref.png", "ref.png", ref)
w = C.ComparisonWidget("evidence.png", img)
w.load(); w.metrics(); app.processEvents()
tables = w.findChildren(QTableWidget)
for t in tables:
    rows = [(t.item(r, 0).text() if t.item(r, 0) else "", t.item(r, 1).text() if t.item(r, 1) else "") for r in range(min(t.rowCount(), 20))]
    print("metrics:", [x for x in rows if any(x)][:14])
# median filtering model with xgboost 3
from gui.sherloq_app.tools.various.median import MedianWidget
m = MedianWidget(img)
m.prepare(); app.processEvents()
print("median prob mean", None if m.prob is None else float(np.mean(m.prob)))
# rawpy: decode a DNG made by writing a raw file is not possible here; check the import and API
import rawpy
print("rawpy", rawpy.__version__, hasattr(rawpy, "imread"))
import magic
print("magic", magic.from_buffer(cv.imencode(".png", img)[1].tobytes(), mime=True))
print("errors", len(errors)); [print(e[-700:]) for e in errors]
