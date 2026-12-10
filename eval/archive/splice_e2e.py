import os, sys, time, numpy as np, cv2
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import gui.sherloq_app.main as main_mod  # imports every tool module
print("tensorflow loaded:", "tensorflow" in sys.modules)
from gui.sherloq_app.tools.tampering.splicing import SplicingWidget
img = cv2.imread("screenshots/7_tampering.png")
img = cv2.resize(img, (800, 472))
w = SplicingWidget(img)
t = time.time(); w.estimate_noise(); w.compute_map(); print("splicing ok, map", w.map.shape, f"{time.time()-t:.1f}s")
w.resize(1100, 450); w.show(); app.processEvents(); w.grab().save(sys.argv[1])
