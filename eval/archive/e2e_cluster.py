import os, sys, tempfile, numpy as np, cv2
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication, QTabWidget
app = QApplication([])
from tests.test_prnu_cluster import _collection
from gui.sherloq_app.tools.noise.prnu import PrnuWidget, ClusterPage, write_cluster_csv
d = tempfile.mkdtemp(dir=sys.argv[1])
items, truth = _collection()
for i, (im, t) in enumerate(zip(items, truth)):
    p = os.path.join(d, f"img_{i:02d}.png")
    if im is None:
        open(p, "wb").write(b"not an image")
    else:
        cv2.imwrite(p, np.clip(im, 0, 255).astype(np.uint8))
w = PrnuWidget("q.png", np.zeros((64, 64, 3), np.uint8))
page = w.findChild(ClusterPage)
page.set_folder(d); page.crop.setValue(256)
page.worker = None
page._run(); page.worker.wait(); app.processEvents()
print(page.status.text())
for r in range(page.table.rowCount()):
    print([page.table.item(r, c).text() for c in range(4)], page.table.item(r, 4).text()[:60])
write_cluster_csv(os.path.join(d, "g.csv"), page.paths, page.result); print(open(os.path.join(d, "g.csv")).read().splitlines()[:3])
tabs = w.findChild(QTabWidget); tabs.setCurrentIndex(1)
w.resize(760, 560); w.show(); app.processEvents(); w.grab().save(os.path.join(sys.argv[1], "cluster_tab.png"))
