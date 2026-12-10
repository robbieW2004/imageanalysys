import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from tl_doc import layout, render, word_box
from gui.sherloq_app.core import textlines as TL
s=3; L = layout(s); rng = np.random.default_rng(s); f = int(rng.integers(len(L["items"])))
r = TL.analyse(render(L, f, "dark", 30))
for i, w in enumerate(r.words):
    if abs(w.box[1] - 1049) < 8:
        print(i, w.line, w.box, len(r.lines[w.line].words), {k: round(v, 3) for k, v in w.values.items()}, {k: round(v, 1) for k, v in w.scores.items()})
