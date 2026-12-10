import sys, time, importlib.util, numpy as np, cv2 as cv
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("iold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["iold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.core import illuminant as new
for f in sys.argv[2:]:
    img = cv.imread(f)
    t = time.perf_counter(); ga = old.greyness(img); ta = time.perf_counter() - t
    t = time.perf_counter(); gb = new.greyness(img); tb = time.perf_counter() - t
    fa, fb = np.isfinite(ga), np.isfinite(gb)
    print(f.split("/")[-1], "inf mask same", np.array_equal(fa, fb), "max rel", float(np.max(np.abs(ga[fa & fb] - gb[fa & fb]) / np.maximum(ga[fa & fb], 1e-6))), f"{ta:.2f}s -> {tb:.2f}s")
    for m in ("grey", "edge"):
        t = time.perf_counter(); a = old.illuminant_map(img, method=m); ta = time.perf_counter() - t
        t = time.perf_counter(); b = new.illuminant_map(img, method=m); tb = time.perf_counter() - t
        print("  ", m, "global", np.abs(a.global_rgb - b.global_rgb).max() if hasattr(a, "global_rgb") else None, "angle nan same", np.array_equal(np.isnan(a.angle), np.isnan(b.angle)), "max angle diff", np.nanmax(np.abs(a.angle - b.angle)), f"{ta:.2f}s -> {tb:.2f}s")
