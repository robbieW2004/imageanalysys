import os, sys, time, importlib.util, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
spec = importlib.util.spec_from_file_location("pcaold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["pcaold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.tools.colors.pca import PcaWidget
img = cv.imread(sys.argv[2])
for im in (img[:500, :700], img):
    t = time.perf_counter(); a = old.PcaWidget(im); ta = time.perf_counter() - t
    t = time.perf_counter(); b = PcaWidget(im); tb = time.perf_counter() - t
    worst = max(int(np.abs(a.output[3 * c + k].astype(int) - b.view(c, k).astype(int)).max()) for c in range(3) for k in range(3))
    print(im.shape, f"old open {ta:.2f}s new open {tb:.2f}s worst level diff {worst}")
os._exit(0)
