import sys, time, importlib.util, numpy as np, cv2 as cv
sys.path.insert(0, ".")
from gui.sherloq_app.core import hotpixels as new
spec = importlib.util.spec_from_file_location("old", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["old"] = old; spec.loader.exec_module(old)
img = cv.imread(sys.argv[2])
rng = np.random.default_rng(1)
for k in range(300):
    y, x, c = rng.integers(0, img.shape[0]), rng.integers(0, img.shape[1]), rng.integers(0, 3)
    img[y, x, c] = 255 if k % 2 else 0
for args in [(16, 2), (8, 1.5), (16, 0.5)]:
    t = time.perf_counter(); a = old.find(img, *args); ta = time.perf_counter() - t
    t = time.perf_counter(); b = new.find(img, *args); tb = time.perf_counter() - t
    same = [(d.y, d.x, d.channel, round(d.delta, 3), round(d.z, 3)) for d in a] == [(d.y, d.x, d.channel, round(d.delta, 3), round(d.z, 3)) for d in b]
    print(args, f"old {ta:.2f}s new {tb:.2f}s", len(a), len(b), "identical" if same else "DIFFERENT")
