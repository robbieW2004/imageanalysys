import os, sys, time, importlib.util, numpy as np, cv2 as cv, resource
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
spec = importlib.util.spec_from_file_location("rold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["rold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.tools.tampering.resampling import ResamplingWidget
from gui.sherloq_app.core import resampling as R
img = cv.imread(sys.argv[2])
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)[:900, :1300].astype(float); g = (g - g.min()) / g.max()
pm = R.probability_map(g, 1)
a, b = old.ResamplingWidget(sys.argv[2], img), ResamplingWidget(sys.argv[2], img)
for combo in [dict(hanning=1, simple=1, up=1, center=0, rescale=1), dict(hanning=0, simple=0, up=0, center=1, rescale=0), dict(hanning=1, simple=0, up=1, center=1, rescale=1), dict(hanning=0, simple=1, up=0, center=0, rescale=0)]:
    for w in (a, b):
        w.hanning_check.setChecked(bool(combo["hanning"])); w.rotationally_invariant_window_check.setChecked(not combo["hanning"])
        w.simple_highpass_check.setChecked(bool(combo["simple"])); w.complex_highpass_check.setChecked(not combo["simple"])
        w.upsample_check.setChecked(bool(combo["up"])); w.center_four_check.setChecked(bool(combo["center"])); w.rescale_check.setChecked(bool(combo["rescale"]))
    x, y = a.calculate_fourier_map(pm), b.calculate_fourier_map(pm)
    print(combo, x.shape == y.shape, f"max rel diff {np.abs(x - y).max() / np.abs(x).max():.2e}")
os._exit(0)
