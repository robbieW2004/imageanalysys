import os, sys, time, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([]); app.setOrganizationName("SherloqTest")
from gui.sherloq_app.tools.evidence.calibrated import CalibratedWidget
S = sys.argv[1]
path = f"{S}/q_splice.jpg"
w = CalibratedWidget(path, cv.imread(path))
w.set_folder(f"{S}/calib_ref")
t = time.time(); w._run()
while w.worker.isRunning(): app.processEvents(); time.sleep(0.05)
app.processEvents(); print("elapsed %.1fs" % (time.time() - t))
print(w.summary.text()); print(w.warnings.text())
w.resize(1200, 600); w.show(); app.processEvents()
w.grab().save(f"{S}/calibrated.png")
