import os, sys, time, importlib.util, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
spec = importlib.util.spec_from_file_location("spold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["spold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.tools.colors.space import SpaceWidget, convert
img = cv.imread(sys.argv[2])
t = time.perf_counter(); a = old.SpaceWidget(img); ta = time.perf_counter() - t
t = time.perf_counter(); b = SpaceWidget(img); tb = time.perf_counter() - t
print(f"open old {ta:.2f}s new {tb:.2f}s")
for n in ("rgb", "ycrcb", "xyz", "lab", "luv", "gray", "hsv", "hls", "cmyk"):
    t = time.perf_counter(); c = convert(img, n); tc = time.perf_counter() - t
    o = getattr(a, n)
    d = np.abs(o.astype(int) - c.astype(int))
    print(n, o.shape == c.shape, f"{tc:.2f}s max diff {d.max()} pixels differing {(d > 0).mean():.2e}")
os._exit(0)
