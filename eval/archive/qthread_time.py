import os, sys, time, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import skimage.data as d
from gui.sherloq_app.tools.evidence.region import RegionWorker
img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
m = np.zeros(img.shape[:2], bool); m[300:400,330:450]=True
t0=time.time()
w = RegionWorker(img, m, sys.argv[1].split(","))
w.progress.connect(lambda n: print(n, "%.1f" % (time.time()-t0), flush=True))
w.start()
while w.isRunning(): app.processEvents(); time.sleep(0.05)
print("done %.1f" % (time.time()-t0))
