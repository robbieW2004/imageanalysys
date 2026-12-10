import os, sys, time, importlib.util, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
spec = importlib.util.spec_from_file_location("pold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["pold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.tools.colors.pca import PcaWidget
for f in sys.argv[2:]:
    img = cv.imread(f)
    t = time.perf_counter(); a = old.PcaWidget(img); ta = time.perf_counter() - t
    t = time.perf_counter(); b = PcaWidget(img); tb = time.perf_counter() - t
    worst = 0; count = 0
    for c in range(3):
        for k in range(3):
            x, y = a.view(c, k).astype(int), b.view(c, k).astype(int)
            worst = max(worst, np.abs(x - y).max()); count += int((x != y).any(axis=-1).sum())
    print(f.split("/")[-1], f"open {ta:.2f}s -> {tb:.2f}s  worst level diff {worst}  pixels differing {count}")
os._exit(0)
