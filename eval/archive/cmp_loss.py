import sys, time, importlib.util, numpy as np, cv2 as cv
sys.path.insert(0, ".")
from gui.sherloq_app.core import jpeg as J, history as H
img = cv.imread(sys.argv[1])
x = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
# exactness of the block claim
s = J.block_strips(x, 1 << 20)
h, w = x.shape; rows = np.linspace(0, h // 8 - 1, s.shape[0] // 8).round().astype(int) * 8
for q in (30, 75, 95):
    full = J.compress_jpg(x, q, False); part = J.compress_jpg(s, q, False)
    ref = full[rows[:, None] + np.arange(8)].reshape(-1, w)
    print("q", q, "strip blocks identical:", np.array_equal(ref, part))
t = time.perf_counter(); a = J.loss_curve(img, normalize=False, max_pixels=0); ta = time.perf_counter() - t
t = time.perf_counter(); b = J.loss_curve(img, normalize=False); tb = time.perf_counter() - t
print(f"full {ta:.2f}s strips {tb:.2f}s max rel diff {np.max(np.abs(a - b) / np.maximum(a, 1e-9)):.3%}")
print("dip ratios full/strips at selected q:", [(q, round(J.dip_ratio(a, q - 1), 3), round(J.dip_ratio(b, q - 1), 3)) for q in (50, 75, 85, 90, 95)])
for f in ("quality_from_pixels",):
    print(f, getattr(J, f)(img))
for quality in (60, 80, 92):
    for first in (None, 55, 70):
        im = img
        if first:
            im = cv.imdecode(cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, first])[1], 1)
        im = cv.imdecode(cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, quality])[1], 1)
        ca = J.loss_curve(im, normalize=False, max_pixels=0); cb = J.loss_curve(im, normalize=False)
        pa = J.quality_from_pixels.__wrapped__(im) if hasattr(J.quality_from_pixels, "__wrapped__") else None
        ea = H.earlier_quality.__globals__  # noqa
        best = lambda c, last: max(((J.dip_ratio(c, i), i + 1) for i in range(1, 99) if last is None or i + 1 <= last - 3), default=(0, None))
        print(f"q{quality} first {first}: best dip full {best(ca, quality)} strips {best(cb, quality)}; last-quality dip full {best(ca, None)} strips {best(cb, None)}")
