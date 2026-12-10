import sys, os, io, zipfile, struct, zlib, time, traceback; S=sys.argv[1]
sys.path.insert(0, "tests")
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np, cv2 as cv
from PySide6.QtWidgets import QApplication, QFileDialog
app = QApplication([])
errors = []
sys.excepthook = lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb)))
from test_stego import _natural, _write, _zip, _chunk
from gui.sherloq_app.core import stego_extract as SE
from PIL import Image
img = _natural(1, (256, 384))
planes = {c: cv.cvtColor(img, cv.COLOR_BGR2RGB)[:, :, i].copy() for i, c in enumerate("RGB")}
planes = _write(planes, SE.Layout("RGB", "b1", "rows", True), b"The drop is at the old mill, Thursday 3 am. Burn this.")
rgb = np.dstack([planes["R"], planes["G"], planes["B"]])
alpha = np.full(rgb.shape[:2], 255, np.uint8); alpha[200:, :] = 0
buf = io.BytesIO(); Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(buf, "PNG"); png = buf.getvalue()
png = png[:33] + _chunk(b"tEXt", b"Comment\0nothing to see here") + png[33:] + _zip()
path = S + "/stegofiles/planted.png"; open(path, "wb").write(png)
from gui.sherloq_app.core.utility import load_image
from gui.sherloq_app.tools.stego.hidden_data import HiddenDataWidget
from gui.sherloq_app.tools.stego.hidden_content import HiddenContentWidget
from gui.sherloq_app.tools.stego.lsb import LsbWidget
from gui.sherloq_app.tools.stego.extract import ExtractWidget
from gui.sherloq_app.tools.stego.jpeg_stego import JpegStegoWidget
image = cv.imread(path, cv.IMREAD_COLOR)
def wait(w):
    t = time.time()
    while getattr(w, "worker", None) is not None and w.worker.isRunning() and time.time() - t < 60:
        app.processEvents(); time.sleep(0.02)
    for _ in range(20): app.processEvents()
w = HiddenDataWidget(path); print("DATA:", w.summary.text()[:200]); print([r.title for r in w.rows])
for i in range(w.table.rowCount()): w.table.selectRow(i); app.processEvents()
w = HiddenContentWidget(path, image); wait(w); print("CONTENT:", w.summary.text()[:300])
for i in range(w.view_combo.count()): w.view_combo.setCurrentIndex(i); app.processEvents()
w.reseed()
w = LsbWidget(path, image); wait(w); print("LSB:", w.summary.text()[:300]); w.block_spin.setValue(32); wait(w)
w = ExtractWidget(path, image); print("EXTRACT:", w.summary.text()[:300]); print(w.dump.toPlainText()[:300])
w.read_manual(); QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (S + "/stegofiles/out.bin", "")); w.save()
w = JpegStegoWidget(path, image); wait(w); print("JPEG:", w.summary.text()[:300])
jp = S + "/stegofiles/plain.jpg"; cv.imwrite(jp, img)
for cls in (HiddenDataWidget,):
    w = cls(jp); print("JPG DATA:", w.summary.text()[:120])
for cls in (HiddenContentWidget, LsbWidget, ExtractWidget, JpegStegoWidget):
    w = cls(jp, cv.imread(jp)); wait(w); print("JPG", cls.__name__, w.summary.text()[:160])
w = HiddenDataWidget(None); print(w.summary.text())
print("errors:", len(errors)); print("\n".join(errors[:3]))
