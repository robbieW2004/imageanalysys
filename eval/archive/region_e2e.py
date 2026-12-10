import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import skimage.data as d
from gui.sherloq_app.tools.evidence.region import RegionTestWidget
from gui.sherloq_app.bench import forge
img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
donor = cv.cvtColor(d.coffee(), cv.COLOR_RGB2BGR)
donor = cv.resize(donor, (512, 512))
# splice a donor patch with a different JPEG history into a JPEG photo
base = forge.jpeg(img, 70)
mask = np.zeros(img.shape[:2], bool); mask[300:400, 330:450] = True
forged = base.copy(); forged[mask] = forge.jpeg(donor, 95)[mask]
forged = forge.jpeg(forged, 90)
w = RegionTestWidget(forged)
for x, y in [(330, 300), (450, 400)]: pass
w.shape_combo.setCurrentText("Rectangle")
w._on_click(330, 300); w._on_click(449, 399)
print("mask px", w.mask.sum())
t = time.time(); w._run(); w.worker.progress.connect(lambda n: print(n, "%.1f" % (time.time()-t), flush=True))
while w.worker.isRunning(): app.processEvents(); time.sleep(0.05)
app.processEvents()
print("elapsed %.1fs" % (time.time() - t))
for r in range(w.table.rowCount()):
    print("  ", " | ".join(w.table.item(r, c).text() for c in range(4)))
print(w.summary.text())
w.resize(1400, 800); w.show(); app.processEvents(); w.view.zoom_fit(); app.processEvents()
w.grab().save(os.path.join(sys.argv[1], "region_test.png"))
w._row_clicked(0, 0); app.processEvents()
w.grab().save(os.path.join(sys.argv[1], "region_test_map.png"))
# control: same test on an untouched area
w._clear_region(); w._on_click(40, 40); w._on_click(159, 139)
w._run()
while w.worker.isRunning(): app.processEvents(); time.sleep(0.05)
app.processEvents(); print("control:", w.summary.text())
