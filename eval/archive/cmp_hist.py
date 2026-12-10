import sys, time, importlib.util, numpy as np, cv2 as cv
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("hold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["hold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.core import history as new
rng = np.random.default_rng(1)
for f in sys.argv[2:]:
    img = cv.imread(f); 
    for crop in [(0, 0), (3, 5), (1, 7)]:
        g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)[crop[0]:, crop[1]:]
        for ex in (False, True):
            t = time.perf_counter(); a = old.block_grid(g, ex); ta = time.perf_counter() - t
            t = time.perf_counter(); b = new.block_grid(g, ex); tb = time.perf_counter() - t
            same = all(getattr(a, ax).offset == getattr(b, ax).offset and getattr(a, ax).agreement == getattr(b, ax).agreement for ax in "yx")
            dr = max(abs(a.y.ratio - b.y.ratio), abs(a.x.ratio - b.x.ratio), np.abs(a.x.profile - b.x.profile).max())
            print(f"{f.split('/')[-1]} {crop} ex={ex} same={same} diff={dr:.1e} {ta:.2f}s -> {tb:.2f}s")
    t = time.perf_counter(); a = old.resampling(g); ta = time.perf_counter() - t
    t = time.perf_counter(); b = new.resampling(g); tb = time.perf_counter() - t
    print("  resampling", a.strength == b.strength, a.x.frequency == b.x.frequency, a.y.frequency == b.y.frequency, f"{a.x.ratio:.3f} {b.x.ratio:.3f} {a.y.ratio:.3f} {b.y.ratio:.3f}", f"{ta:.2f}s -> {tb:.2f}s")
