import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from tl_doc import layout, render, word_box
from gui.sherloq_app.core import textlines as TL
for s in range(10):
    L = layout(s); rng = np.random.default_rng(s); f = int(rng.integers(len(L["items"])))
    r = TL.analyse(render(L, f, "shift", 3))
    fb = word_box(L, f)
    for i in r.flagged:
        w = r.words[i]
        print(s, "forged", fb, "flag", w.box, "line", w.line, "nwords", len(r.lines[w.line].words), w.reasons(), {k: round(v,2) for k,v in w.scores.items()})
