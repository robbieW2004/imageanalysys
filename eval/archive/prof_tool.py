import os, sys, time, cProfile, pstats, cv2 as cv, importlib
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
mod, cls = sys.argv[2].rsplit(".", 1)
W = getattr(importlib.import_module(mod), cls)
img = cv.imread(sys.argv[1])
args = (sys.argv[1], img) if len(sys.argv) > 3 and sys.argv[3] == "fn" else (img,)
pr = cProfile.Profile(); t = time.perf_counter(); pr.enable()
w = W(*args); app.processEvents()
pr.disable(); print("total", time.perf_counter() - t)
pstats.Stats(pr).sort_stats("tottime").print_stats(14)
os._exit(0)
