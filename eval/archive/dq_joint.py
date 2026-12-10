import sys
import numpy as np
sys.path.insert(0,'tests')
from test_dq import _photo
from gui.sherloq_app.core import dq
from gui.sherloq_app.core.jpeg import get_tables, ZIG_ZAG
from gui.sherloq_app.bench.forge import jpeg
import cv2 as cv
extra = [cv.imread(p) for p in sys.argv[1:]]
imgs = [_photo(1), _photo(2)] + [e[:512,:512] for e in extra if e is not None]
for i, base in enumerate(imgs):
  for a,b in [(50,80),(60,90),(75,90),(85,95),(30,70),(90,75),(80,80),(70,None),(95,None),(50,None)]:
    img = jpeg(base, a) if b is None else jpeg(jpeg(base, a), b)
    q2 = b or a
    r = dq.analyse(img, get_tables(q2)[:, :, 0])
    fits = r.fits
    tot = sum(f.base for f in fits)
    gains = []
    for q in range(1, 101):
        t = get_tables(q)[:, :, 0]
        e = sum(f.errors[min(int(t[tuple(ZIG_ZAG[f.index])]), len(f.errors)) - 1] for f in fits)
        gains.append(1 - e / tot)
    gains = np.array(gains)
    best = int(np.argmax(gains)) + 1
    print(i, a, b, best, round(gains.max(), 3), 'at q2:', round(gains[q2-1],3))
