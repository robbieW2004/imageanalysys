import os, sys, time, importlib.util, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
spec = importlib.util.spec_from_file_location("cold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["cold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.tools.tampering.contrast import ContrastWidget
img = cv.imread(sys.argv[2])
eq = img.copy(); eq[500:1500, 800:2000] = cv.convertScaleAbs(eq[500:1500, 800:2000], alpha=1.6, beta=-60)  # enhanced region
for im in (eq, eq[:300, :450], np.ascontiguousarray(eq[:70, :90])):
    for bi in (0, 1, 3):
        a = old.ContrastWidget(im); a.block_combo.setCurrentIndex(bi)
        t = time.perf_counter(); a.process(); ta = time.perf_counter() - t
        b = ContrastWidget(im); b.block_combo.setCurrentIndex(bi)
        t = time.perf_counter(); b.process(); tb = time.perf_counter() - t
        d = [int(np.abs(getattr(a, n).astype(int) - getattr(b, n).astype(int)).max()) for n in ("error", "chsim", "joint")]
        frac = [float((np.abs(getattr(a, n).astype(int) - getattr(b, n).astype(int)) > 1).mean()) for n in ("error", "chsim", "joint")]
        print(im.shape, a.block_combo.currentText(), f"old {ta:.2f}s new {tb:.3f}s max level diff {d} share >1 {frac}")
os._exit(0)
