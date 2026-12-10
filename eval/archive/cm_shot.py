import sys, time, cv2 as cv, numpy as np
sys.path.insert(0, ".")
from cm_diag2 import forge
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.tampering.dense_cloning import DenseCloningWidget
img = cv.imread(sys.argv[1] + '/cam/real/' + sys.argv[2])
h, w = img.shape[:2]; s = 300
fake, gt, M = forge(img, h//5, w//6, h//2, int(w*0.6), s, 35)
fake = cv.imdecode(cv.imencode('.jpg', fake, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1)
wdg = DenseCloningWidget(fake); wdg.resize(1400, 850); wdg.show()
t = time.time()
while wdg.result is None and time.time() - t < 120: app.processEvents(); time.sleep(0.05)
for _ in range(20): app.processEvents(); time.sleep(0.05)
wdg.grab().save(sys.argv[1] + '/cm_widget.png'); print(wdg.summary.text()[:600])
for i in (1, 2):
    wdg.view_combo.setCurrentIndex(i)
    for _ in range(10): app.processEvents(); time.sleep(0.05)
    wdg.grab().save(sys.argv[1] + f'/cm_widget{i}.png')
