import os, sys, time, importlib.util, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"; sys.path.insert(0, ".")
from PySide6.QtWidgets import QApplication
app = QApplication([])
spec = importlib.util.spec_from_file_location("fold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["fold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.tools.detail.frequency import FrequencyWidget
for f in sys.argv[2:]:
    img = cv.imread(f)
    t = time.perf_counter(); a = old.FrequencyWidget(img); ta = time.perf_counter() - t
    t = time.perf_counter(); b = FrequencyWidget(img); tb = time.perf_counter() - t
    print(f.split("/")[-1], f"open {ta:.2f}s -> {tb:.2f}s")
    for split, smooth, thr in ((15, 25, 0), (40, 0, 0), (5, 60, 30), (0, 0, 0), (100, 10, 0)):
        for w in (a, b):
            w.split_spin.blockSignals(True); w.smooth_spin.blockSignals(True); w.thr_spin.blockSignals(True)
            w.split_spin.setValue(split); w.smooth_spin.setValue(smooth); w.thr_spin.setValue(thr)
        t = time.perf_counter(); a.process(); ta = time.perf_counter() - t
        t = time.perf_counter(); b.process(); tb = time.perf_counter() - t
        d = []
        for va, vb in ((a.low_viewer, b.low_viewer), (a.high_viewer, b.high_viewer), (a.mag_viewer, b.mag_viewer), (a.phase_viewer, b.phase_viewer)):
            x = (va.processed if va.processed is not None else va.original).astype(int)
            y = (vb.processed if vb.processed is not None else vb.original).astype(int)
            d.append((int(np.abs(x - y).max()), round(float((x != y).mean()) * 100, 3)))
        print(f"  split {split} smooth {smooth} thr {thr}: (max diff, % differing) low/high/mag/phase {d}  {ta:.2f}s -> {tb:.2f}s")
os._exit(0)
