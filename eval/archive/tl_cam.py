import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from tl_doc import layout, render, camera
from gui.sherloq_app.core import textlines as TL
from collections import Counter
N = int(sys.argv[2]); fp = 0; words = 0; why = Counter(); sc = []
for s in range(N):
    L = layout(s)
    r = TL.analyse(camera(render(L), s))
    fp += len(r.flagged); words += len(r.words); sc.append([r.scale[f] for f in TL.FEATURES])
    for i in r.flagged:
        for t in r.words[i].reasons(): why[t.split()[1] if t[0].isdigit() else t.split()[0]] += 1
print(f"camera clean: {fp} flagged of {words}; scale median {np.median(sc,0).round(3)}; {dict(why)}")
