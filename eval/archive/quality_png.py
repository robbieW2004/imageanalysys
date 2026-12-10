import os, sys, traceback, cv2 as cv, warnings
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication, QLabel
app = QApplication([])
import skimage.data as d
from gui.sherloq_app.tools.jpeg.quality import QualityWidget
for name, q in (("png_from_q70", 70), ("png_never_jpeg", None)):
    img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
    if q: img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], cv.IMREAD_COLOR)
    fn = os.path.join(sys.argv[1], name + ".png"); cv.imwrite(fn, img)
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            qw = QualityWidget(fn, img)
        msgs = [l.text() for l in qw.findChildren(QLabel) if "quality" in l.text().lower()]
        print(name, "->", msgs[-1] if msgs else "no result label", "| warnings:", sorted({str(x.message)[:90] for x in w})[:2])
    except Exception:
        print(name, "FAILED:", traceback.format_exc().strip().splitlines()[-1])
