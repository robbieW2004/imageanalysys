import sys, time, types, numpy as np, cv2 as cv
sys.path.insert(0, ".")
import importlib.util
spec = importlib.util.spec_from_file_location("oldres", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["oldres"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.core import resampling as R
W = old.ResamplingWidget
fake = types.SimpleNamespace()
for n in ("build_matrices_for_processing_3x3", "build_matrices_for_processing_5x5", "compute_residual_3x3", "compute_residual_5x5"):
    setattr(fake, n, types.MethodType(getattr(W, n), fake))
img = cv.imread(sys.argv[2], cv.IMREAD_GRAYSCALE)
img = cv.resize(img, (90, 70), interpolation=cv.INTER_LINEAR)
img = cv.resize(img, (130, 100), interpolation=cv.INTER_LINEAR)  # resampled
img = img - img.min(); img = img / img.max()
for radius, meth in ((1, W.calculate_probability_map_3x3), (2, W.calculate_probability_map_5x5)):
    k = (2 * radius + 1) ** 2 - 1
    a0 = np.random.default_rng(0).random(k)
    np.random.rand = lambda n, a0=a0: a0.copy()
    t = time.perf_counter(); o = meth(fake, img); to = time.perf_counter() - t
    t = time.perf_counter(); n = R.probability_map(img, radius, seed=0); tn = time.perf_counter() - t
    print(radius, o.shape, n.shape, f"old {to:.2f}s new {tn:.3f}s max abs diff {np.abs(o - n).max():.2e}")
for shape in ((64, 64), (31, 47)):
    print(shape, np.abs(W.make_rotational_invariant_window(None, shape) - R.rotation_invariant_window(shape)).max(),
          np.abs(W.make_high_pass_filter(None, shape) - R.high_pass(shape)).max())
