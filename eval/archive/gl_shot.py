import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
sys.path.insert(0, "tests")
from test_glyphs import _page, _paste
from gui.sherloq_app.core import glyphs as GL
from gui.sherloq_app.tools.tampering.glyphs import GlyphsWidget
img = _page(11, h=900, w=1200)
forged, src, dst = _paste(img, GL.analyse(img), np.random.default_rng(3))
forged = cv.imdecode(cv.imencode(".jpg", forged, [cv.IMWRITE_JPEG_QUALITY, 100])[1], cv.IMREAD_COLOR)
print("src", src, "dst", dst)
w = GlyphsWidget(forged); w.resize(1500, 900); w.show()
t = time.time()
while w.result is None and time.time() - t < 60:
    app.processEvents(); time.sleep(0.05)
print(w.result.summary())
if w.list.count(): w.list.setCurrentRow(0)
for _ in range(20): app.processEvents()
w.grab().save(sys.argv[1])
