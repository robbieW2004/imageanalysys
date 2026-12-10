import sys, time, cv2 as cv, numpy as np
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.noise.nlf import NoiseLevelWidget
img = cv.imread(sys.argv[1] + '/cam/real/Canon_EOS_100D.jpg')
h, w = img.shape[:2]; y0, x0 = h // 3, w // 3
img[y0:y0+700, x0:x0+700] = cv.GaussianBlur(img, (0, 0), 1.2)[y0:y0+700, x0:x0+700]
img = cv.imdecode(cv.imencode('.jpg', img, [cv.IMWRITE_JPEG_QUALITY, 97])[1], 1)
wdg = NoiseLevelWidget(img); wdg.resize(1400, 800); wdg.show()
t = time.time()
while wdg.result is None and time.time() - t < 60: app.processEvents(); time.sleep(0.05)
for _ in range(20): app.processEvents(); time.sleep(0.05)
wdg.grab().save(sys.argv[1] + '/nlf_widget.png'); print(wdg.summary.text()[:400])
