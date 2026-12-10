import sys, time, importlib.util, numpy as np, cv2 as cv
sys.path.insert(0, ".")
from gui.sherloq_app.core import illuminant as new
spec = importlib.util.spec_from_file_location("old", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["old"] = old; spec.loader.exec_module(old)
for path in sys.argv[2:]:
    img = cv.imread(path)
    print(path.split("/")[-1], img.shape)
    for name, f in [("usable", lambda M: M.usable(img)), ("greyness", lambda M: M.greyness(img)),
                    ("grey", lambda M: M.illuminant_map(img)), ("edge", lambda M: M.illuminant_map(img, method="edge")),
                    ("grey cell 7", lambda M: M.illuminant_map(img, cell=7)),
                    ("contrast", lambda M: M.neighbour_contrast(M.illuminant_map(img))),
                    ("score", lambda M: M.score_map(img))]:
        t = time.perf_counter(); a = f(old); ta = time.perf_counter() - t
        t = time.perf_counter(); b = f(new); tb = time.perf_counter() - t
        def arrs(x):
            return [x.local_rgb, x.angle, x.weight, x.global_rgb] if hasattr(x, "angle") else [x]
        diffs = []
        for u, v in zip(arrs(a), arrs(b)):
            u = np.asarray(u, float); v = np.asarray(v, float)
            if not np.array_equal(np.isfinite(u), np.isfinite(v)):
                diffs.append("nan mask differs %d" % (np.isfinite(u) != np.isfinite(v)).sum()); continue
            fu = np.isfinite(u)
            diffs.append("%.2e" % (np.abs(u[fu] - v[fu]).max() / (np.abs(u[fu]).max() + 1e-12) if fu.any() else 0))
        print(f"  {name:12s} old {ta:6.2f}s new {tb:6.2f}s  rel diff {diffs}")
