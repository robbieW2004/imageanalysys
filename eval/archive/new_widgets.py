import os, sys, time, traceback, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
errors = []
sys.excepthook = lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb)))
from gui.sherloq_app.core import stego_bpcs as BP
from gui.sherloq_app.tools.stego.watermark import InvisibleWatermarkWidget
from gui.sherloq_app.tools.stego.pvd import PVDWidget
from gui.sherloq_app.tools.stego.bpcs import BPCSWidget
S = sys.argv[1]
wm = cv.imread(S + "/wm_small.png"); pvd = cv.imread(S + "/pvd_marked.png")
bp = pvd.copy(); bp[..., 0] = BP.embed(bp[..., 0], b"BPCS secret text in the blue channel. " * 40, 34, "gray")
def run(cls, img, attr, views):
    w = cls(None, img); t = time.time()
    while getattr(w, attr) is None and time.time() - t < 120:
        app.processEvents(); time.sleep(0.05)
    r = getattr(w, attr); print(cls.__name__, "done" if r is not None else "TIMEOUT", (r.summary()[:150] if r is not None else ""))
    views(w); app.processEvents()
run(InvisibleWatermarkWidget, wm, "result", lambda w: [w.view_combo.setCurrentIndex(i) for i in range(4)])
run(PVDWidget, pvd, "report", lambda w: [w.view_combo.setCurrentIndex(1), w.table.selectRow(3)])
run(BPCSWidget, bp, "report", lambda w: [w.plane_spin.setValue(p) for p in range(8)] + [w.table.selectRow(2)])
print("errors", len(errors)); [print(e[-600:]) for e in errors]
os._exit(0)
