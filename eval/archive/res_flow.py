import os, sys, types, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
from matplotlib.backend_bases import MouseButton
from gui.sherloq_app.tools.tampering.resampling import ResamplingWidget
img = cv.imread(sys.argv[1])
w = ResamplingWidget(sys.argv[1], img); w.resize(1200, 900); w.show(); app.processEvents()
v = w.probability_image_canvas_object
print("initial", v.artist.get_array().shape, v.artist.get_extent())
h, wd = w.imagegray.shape
w.axes.set_xlim(100, 300); w.axes.set_ylim(250, 50); w.canvas.draw()
print("zoomed", v.artist.get_array().shape, [round(e, 1) for e in v.artist.get_extent()])
crop = w.imagegray[50:251, 100:301] if h > 250 else None
a = v.artist.get_array()
if crop is not None and a.shape == crop.shape[:2] or a.shape[0] >= 200:
    print("zoom shows full resolution:", a.shape)
w.axes.set_xlim(-0.5, wd - 0.5); w.axes.set_ylim(h - 0.5, -0.5)
ev = lambda x, y, b=MouseButton.LEFT: types.SimpleNamespace(inaxes=w.axes, xdata=x, ydata=y, button=b)
w.probability_check.setChecked(True)
for p in [(40, 60), (min(400, wd - 10), min(300, h - 10)), (20, 20)]:
    w.click_on_canvas(ev(*p))
w.click_on_canvas(ev(0, 0, MouseButton.RIGHT))
print("points", w.selected_points_probability, "shared?", np.shares_memory(w.imagegray, w.imagegray_nomalized_copy), "drawn min", w.imagegray[60, 40:45])
w.calculate_probability_maps(); app.processEvents()
print("prob maps", [m.shape for m in w.probability_maps], w.imagegray_nomalized_copy.min(), w.imagegray_nomalized_copy.max())
w.probability_check.setChecked(False); w.fourier_check.setChecked(True)
for p in [(60, 80), (min(360, wd - 20), min(280, h - 20))]:
    w.click_on_canvas(ev(*p))
w.calculate_fourier_maps(); app.processEvents()
print("fourier maps", [m.shape for m in w.fourier_maps])
print("axes", [ax.images[0].get_array().shape for ax in w.figure_four.axes])
w.figure_four.savefig(os.path.join(sys.argv[2], "res_four.png"), dpi=60)
w.canvas.figure.savefig(os.path.join(sys.argv[2], "res_prob.png"), dpi=60)
os._exit(0)
