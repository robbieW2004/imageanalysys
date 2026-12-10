import os, sys, tempfile, numpy as np, cv2
sys.path.insert(0, os.getcwd())
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import tests.test_prnu as t
from gui.sherloq_app.tools.noise.prnu import PrnuWorker, PrnuWidget
d = tempfile.mkdtemp(dir=sys.argv[1]); ds = os.path.join(d, "ds"); os.makedirs(ds)
cams = {"Cam_A": t._camera(10), "Cam_B": t._camera(20), "Cam_C": t._camera(30)}
for name, k in cams.items():
    rng = np.random.default_rng(hash(name) % 1000)
    for i in range(10):
        cv2.imwrite(os.path.join(ds, f"{name}_{i}.png"), np.clip(t._shot(rng, k), 0, 255).astype(np.uint8))
cv2.imwrite(os.path.join(ds, "Cam_A_odd.png"), np.zeros((50, 50), np.uint8))  # wrong size, must be ignored
q = np.clip(t._shot(np.random.default_rng(1), cams["Cam_B"]), 0, 255).astype(np.uint8)
query = cv2.cvtColor(q, cv2.COLOR_GRAY2BGR)
h5 = os.path.join(d, "fp", "prnu.h5")

def run(ds_dir):
    w = PrnuWorker(query, h5, ds_dir); out = {}
    w.progress.connect(lambda p, m: out.setdefault("msgs", []).append(m))
    w.result_ready.connect(lambda r: out.__setitem__("res", r))
    w.error.connect(lambda e: out.__setitem__("err", e))
    w.run()  # synchronous, same thread
    return out

o = run(ds); print("first:", [(c, round(s)) for c, s in o["res"]], o.get("err"))
o = run(ds); print("rerun skips:", sum("unchanged" in m for m in o["msgs"]))
o = run(None); print("h5 only:", o["res"][0][0])
import h5py
with h5py.File(h5) as f: print({k: dict(f[k].attrs)["n_used"] for k in f})
wd = PrnuWidget("x.png", query); wd.hdf5_path = h5; wd._check_hdf5(); print("widget:", wd.found_label.text().splitlines()[0])
wd._on_finished(o["res"]); print("verdict:", wd.verdict.text().strip(), "| conf:", wd.table.item(0, 3).text(), wd.table.item(1, 3).text())
