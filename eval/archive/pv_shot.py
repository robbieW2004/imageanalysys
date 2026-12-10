import sys, time, glob, numpy as np, cv2 as cv
sys.path[:0] = ["/home/user/imageanalysys", "/home/user/imageanalysys/tests"]
from PySide6.QtWidgets import QApplication
app = QApplication([])
from test_provenance import _splice
from gui.sherloq_app.tools.general.donor import DonorWidget
from gui.sherloq_app.core import provenance as PV
files = sorted(glob.glob("pv_folder/*.jpg"))
donor = PV.read(files[5]); host = PV.read(sorted(glob.glob("cam/real/*.jpg"))[80])
dh, dw = donor.shape[:2]; H, W = host.shape[:2]
s = int(0.18 * dw)
comp, roi = _splice(donor, host, (int(dw * 0.45), int(dh * 0.35), s), 0.9 * W / dw, 12.0, (int(W * 0.5), int(H * 0.3)))
cv.imwrite("pv_query.jpg", comp)
w = DonorWidget("pv_query.jpg", comp); w.resize(1600, 900); w.show()
w.folder = "pv_folder"; w.roi = roi; w._update_labels()
w._search()
t = time.time()
while w.worker.isRunning() and time.time() - t < 300:
    app.processEvents(); time.sleep(0.05)
for _ in range(20): app.processEvents(); time.sleep(0.05)
w.view.zoom_fit()
for _ in range(5): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1])
print(w.summary.text()); print([w.list.item(i).text() for i in range(w.list.count())]); print("truth", files[5])
