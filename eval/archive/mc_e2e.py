import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication, QLabel
app = QApplication([])
from gui.sherloq_app.core.utility import load_image
import cv2 as cv
from gui.sherloq_app.tools.jpeg.multiple import MultipleWidget
from gui.sherloq_app.core import history
for fn in sys.argv[1:]:
    img = cv.imread(fn)
    w = MultipleWidget(img, fn)
    print(os.path.basename(fn), "|", [l.text() for l in w.findChildren(QLabel) if "<b" in l.text()][0][:260])
    print("   history:", history.as_text(history.reconstruct(img, fn)).replace("\n", " / ")[:400])
