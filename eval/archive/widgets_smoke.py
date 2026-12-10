import os, sys, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import skimage.data as d
img = cv.cvtColor(d.coffee(), cv.COLOR_RGB2BGR)
img[50:150, 350:470] = img[250:350, 100:220].copy()
fn = os.path.join(sys.argv[1], "coffee_cm.png"); cv.imwrite(fn, img)
os.chdir(sys.argv[1])  # ghost maps writes a temp png in the cwd
from gui.sherloq_app.tools.jpeg.ela import ElaWidget
from gui.sherloq_app.tools.noise.noise_estimmation import NoiseWaveletBlockingWidget
from gui.sherloq_app.tools.jpeg.ghostmmaps import GhostmapWidget
from gui.sherloq_app.tools.noise.minmax import MinMaxWidget
from gui.sherloq_app.tools.various.median import MedianWidget
from gui.sherloq_app.tools.tampering.cloning import CloningWidget
def processed(w):
    from gui.sherloq_app.ui.viewer import ImageViewer
    v = w.findChild(ImageViewer); return v.processed if hasattr(v, "processed") else None
w = ElaWidget(img); print("ELA ok")
w = NoiseWaveletBlockingWidget(fn, img); w.calculate_noise_map(); print("Wavelet ok")
w = GhostmapWidget(fn, img); w.processGhostmaps(); print("Ghost ok", w.ghostmaps[0][0].shape)
w = MinMaxWidget(img)
for ch in range(5):
    w.chan_combo.setCurrentIndex(ch); w.preprocess()
print("MinMax ok", int(w.low.sum()), int(w.high.sum()))
w = MedianWidget(img); w.prepare(); print("Median ok", w.prob.shape)
w = CloningWidget(img); w.cluster_spin.setValue(2); w.process(); print("Cloning:", w.status_label.text())
