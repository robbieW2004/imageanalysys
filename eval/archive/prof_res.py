import os, sys, time, threading, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**30
peak = [0.0]
def sampler():
    while True:
        peak[0] = max(peak[0], rss()); time.sleep(0.01)
threading.Thread(target=sampler, daemon=True).start()
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.tampering.resampling import ResamplingWidget
img = cv.imread(sys.argv[1])
def stage(name, f):
    peak[0] = rss(); base = peak[0]; t = time.perf_counter(); f(); app.processEvents(); time.sleep(0.05)
    print(f"{name:14s} {time.perf_counter()-t:6.2f}s  base {base:5.2f}  peak {peak[0]:5.2f} GB  after {rss():5.2f}", flush=True)
w = [None]
stage("init", lambda: w.__setitem__(0, ResamplingWidget(sys.argv[1], img)))
w = w[0]; w.resize(1200, 900); w.show()
stage("show", lambda: None)
stage("probability", w.calculate_probability_maps)
stage("fourier", w.calculate_fourier_maps)
os._exit(0)
