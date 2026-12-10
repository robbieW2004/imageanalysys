import sys, time, numpy as np, cv2 as cv, pywt
sys.path.insert(0, ".")
from gui.sherloq_app.core import dwt as D
rng = np.random.default_rng(0)
worst = 0
for shape in [(5, 7), (300, 517), (1031, 777), (64, 2000), (600, 3)]:
    x = rng.integers(0, 256, shape).astype(np.uint8)
    for w in ("db1", "db8", "sym5", "coif3", "bior2.6", "bior6.8"):
        a = pywt.dwt2(x, w); b = D.dwt2(x, w)
        for p, q in zip([a[0], *a[1]], [b[0], *b[1]]):
            assert p.shape == q.shape; worst = max(worst, np.abs(p - q).max())
        worst = max(worst, np.abs(a[1][2] - D.diagonal(x, w)).max())
        ca, cb = pywt.wavedec2(x, w), D.wavedec2(x, w)
        assert len(ca) == len(cb), (shape, w, len(ca), len(cb))
        for p, q in zip(ca, cb):
            for u, v in zip(p if isinstance(p, tuple) else [p], q if isinstance(q, tuple) else [q]):
                assert u.shape == v.shape; worst = max(worst, np.abs(u - v).max())
        cc = [ca[0]] + [tuple(pywt.threshold(c, 0.3 * np.abs(c).max(), "soft") for c in d) for d in ca[1:]]
        if len(cc) > 2: cc[-1] = (None, cc[-1][1], None)
        ra, rb = pywt.waverec2(cc, w), D.waverec2(cc, w)
        assert ra.shape == rb.shape; worst = max(worst, np.abs(ra - rb).max())
print("all shapes match; worst abs difference", worst)
g = cv.imread(sys.argv[1], 0)
t = time.perf_counter(); c = pywt.wavedec2(g, "db4"); t1 = time.perf_counter() - t
t = time.perf_counter(); c2 = D.wavedec2(g, "db4"); t2 = time.perf_counter() - t
t = time.perf_counter(); pywt.waverec2(c, "db4"); t3 = time.perf_counter() - t
t = time.perf_counter(); D.waverec2(c, "db4"); t4 = time.perf_counter() - t
t = time.perf_counter(); pywt.dwt2(np.double(g), "db8"); t5 = time.perf_counter() - t
t = time.perf_counter(); D.diagonal(np.double(g), "db8"); t6 = time.perf_counter() - t
print(f"wavedec2 {t1:.2f}s -> {t2:.2f}s, waverec2 {t3:.2f}s -> {t4:.2f}s, dwt2 {t5:.2f}s -> diagonal {t6:.2f}s")
