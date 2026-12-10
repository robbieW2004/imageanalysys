import os, sys, tempfile, numpy as np, cv2
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import tests.test_prnu as t
from gui.sherloq_app.tools.noise.prnu import PrnuWorker, PrnuWidget, LocalizeWorker, render_tamper_map
d = tempfile.mkdtemp(dir=sys.argv[1]); ds = os.path.join(d, "ds"); os.makedirs(ds)
for name, k in {"Cam_A": t._camera(10), "Cam_B": t._camera(20)}.items():
    rng = np.random.default_rng(len(name) + ord(name[-1]))
    for i in range(12):
        cv2.imwrite(os.path.join(ds, f"{name}_{i}.png"), np.clip(t._shot(rng, k), 0, 255).astype(np.uint8))
q = cv2.cvtColor(np.clip(t._spliced(), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
h5 = os.path.join(d, "prnu.h5")
wd = PrnuWidget("q.png", q); wd.hdf5_path = h5; wd.dataset_dir = ds
w = PrnuWorker(q, h5, ds); w.result_ready.connect(wd._on_finished); w.error.connect(print); w.run()
print("top:", wd.table.item(0, 1).text(), wd.table.item(0, 2).text(), "| localize enabled:", wd.localize_button.isEnabled())
lw = LocalizeWorker(q, h5, wd._selected_camera()); lw.result_ready.connect(lambda r: wd._on_localized("Cam_A", r)); lw.error.connect(print); lw.run()
print(wd.status_label.text())
wd.resize(700, 900); wd.show(); app.processEvents()
wd.grab().save(os.path.join(sys.argv[1], "prnu_widget.png"))
tamper, rel, s = None, None, None
