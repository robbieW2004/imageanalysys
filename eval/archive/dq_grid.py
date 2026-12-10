import sys; sys.path.insert(0,'tests')
from test_dq import _photo
from gui.sherloq_app.core import dq
from gui.sherloq_app.core.jpeg import get_tables
from gui.sherloq_app.bench.forge import jpeg
for seed in (1,2):
  for a,b in [(50,80),(60,90),(75,90),(85,95),(30,70),(90,75),(80,80),(70,None),(95,None)]:
    img = jpeg(_photo(seed), a) if b is None else jpeg(jpeg(_photo(seed), a), b)
    r = dq.analyse(img, get_tables(b or a)[:, :, 0])
    print(seed,a,b,r.detected, r.first_quality, r.quality_range, round(r.gain,3), round(r.quality_error,2))
