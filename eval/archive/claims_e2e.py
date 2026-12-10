import os, sys, time, cv2 as cv, tempfile, pathlib
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "tests"); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import test_claims as T
from gui.sherloq_app.tools.evidence.claims import ClaimsWidget
d = pathlib.Path(tempfile.mkdtemp())
rgb = T._scene(2); edited = rgb.copy(); edited[300:420, 420:580] = T._scene(9)[:120, :160]
p = T._camera_file(d, edited, thumb_from=rgb, modified="2024:05:03 18:22:10")
w = ClaimsWidget(p, cv.imread(p))
while w.worker.isRunning(): app.processEvents(); time.sleep(0.05)
app.processEvents()
w.resize(1100, 700); w.show(); app.processEvents(); w.grab().save(f"{sys.argv[1]}/claims.png")
open(f"{sys.argv[1]}/claims_report.html", "w").write(w.html_document())
print(len(w.report.inconsistencies), "inconsistencies")
