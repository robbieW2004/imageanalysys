import numpy as np, cv2 as cv, skimage.data as d, time
from gui.sherloq_app.core import dq
from gui.sherloq_app.core.jpeg import get_tables
from gui.sherloq_app.bench.forge import jpeg, double_jpeg
from gui.sherloq_app.bench.metrics import pixel_auc
for name in ["astronaut", "coffee", "chelsea"]:
    img = cv.cvtColor(getattr(d, name)(), cv.COLOR_RGB2BGR)
    for q1, q2 in [(None, 90), (60, 90), (75, 90), (85, 95), (90, 75), (50, 80)]:
        x = jpeg(img, q2) if q1 is None else jpeg(jpeg(img, q1), q2)
        t = time.time(); r = dq.analyse(x, get_tables(q2)[:, :, 0])
        print(f"{name:9s} {str(q1):>4s}->{q2}: detected {r.detected}, first q {r.first_quality} (err {r.quality_error:.2f}) {time.time()-t:.2f}s",
              " q1s:", [f.q1 for f in r.fits][:8], "q2s:", [f.q2 for f in r.fits][:8])
    rng = np.random.default_rng(0)
    for q2 in (95, 90):
        f, m, p = double_jpeg(img, rng)
        f = jpeg(f, q2)
        r = dq.analyse(f, get_tables(q2)[:, :, 0])
        score = dq.expand(r.block_map, f.shape[:2])
        print(f"   forged double_jpeg q1={p['q1']} q2={q2}: detected {r.detected}, pixel AUC {pixel_auc(score, m):.2f}")
