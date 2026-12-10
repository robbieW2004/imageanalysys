import sys, time, importlib.util, numpy as np, cv2 as cv, xgboost as xgb
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("fold", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["fold"] = old; spec.loader.exec_module(old)
from gui.sherloq_app.core import forensics as new
from gui.sherloq_app.paths import model_path
for name in ("median_b64.json",):
    b = xgb.Booster(); b.load_model(model_path(name))
rng = np.random.default_rng(0)
blocks = rng.integers(0, 256, (7, 64, 64)).astype(np.uint8)
blocks[3] = 128; blocks[4] = 0; blocks[5, :32] = 255
fa = np.array([old.median_features(x, 4, 4) for x in blocks]); fb = new.median_features_blocks(blocks, 4, 4)
print("features rel diff", float(np.max(np.abs(fa - fb) / np.maximum(np.abs(fa), 1e-9))))
for f in sys.argv[2:]:
    g = cv.imread(f, 0)
    if g.shape[0] > 2000 and "fast" in sys.argv[0]: g = g[:1500]
    t = time.perf_counter(); pa, va = old.median_probability(g, b); ta = time.perf_counter() - t
    t = time.perf_counter(); pb, vb = new.median_probability(g, b); tb = time.perf_counter() - t
    print(f.split("/")[-1], g.shape, f"{ta:.1f}s -> {tb:.1f}s", "prob max diff", float(np.abs(pa - pb).max()), "var max rel", float(np.max(np.abs(va - vb) / np.maximum(va, 1e-9))))
