import sys, time, glob, cv2 as cv, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.jpeg.compat import CompatWidget
img = cv.imread(sys.argv[1] + "/cam/real/Canon_EOS_100D.jpg")
img = cv.resize(img, None, fx=0.35, fy=0.35, interpolation=cv.INTER_AREA)
img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 80])[1], 1)
h, w = img.shape[:2]
img[h//2:h//2+200, w//5:w//5+200] = img[h//2+37:h//2+237, w//2+13:w//2+213]  # clone stamp
cv.putText(img, "2019", (int(w*0.65), int(h*0.2)), cv.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
cv.imwrite(sys.argv[1] + "/jc_edit.png", img)
wdg = CompatWidget(sys.argv[1] + "/jc_edit.png", img); wdg.resize(1400, 820); wdg.show()
t = time.time()
while wdg.result is None and time.time() - t < 60: app.processEvents(); time.sleep(0.05)
for _ in range(20): app.processEvents(); time.sleep(0.05)
wdg.grab().save(sys.argv[1] + "/jc_widget.png"); print(wdg.summary.text()[:500])
