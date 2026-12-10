import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from tl_doc import layout, render, word_box
from gui.sherloq_app.core import textlines as TL
for kind, a in (("shift", 1.5), ("tilt", 4), ("dark", 30)):
    for s in range(10):
        L = layout(s); rng = np.random.default_rng(s); f = int(rng.integers(len(L["items"])))
        r = TL.analyse(render(L, f, kind, a))
        x, y, w, h = word_box(L, f)
        for i in r.flagged:
            bx, by, bw, bh = r.words[i].box
            if not (bx < x + w and x < bx + bw and by < y + h and y < by + bh):
                print(kind, s, "forged", (x, y, w, h), L["items"][f][0], "other", r.words[i].box, r.words[i].reasons())
