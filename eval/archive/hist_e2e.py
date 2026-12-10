import os, sys, time, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.evidence.history import HistoryWidget
p = sys.argv[2]
w = HistoryWidget(p, cv.imread(p))
while w.worker.isRunning(): app.processEvents(); time.sleep(0.05)
app.processEvents()
w.resize(900, 600); w.show(); app.processEvents()
w.grab().save(f"{sys.argv[1]}/history.png")
w._copy(); print(QApplication.clipboard().text())
