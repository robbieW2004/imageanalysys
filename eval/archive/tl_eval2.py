import sys, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from tl_doc import layout, render, word_box, camera
from tl_eval import hit
from gui.sherloq_app.core import textlines as TL
N = int(sys.argv[2])
fp = words = pages = 0
for s in range(N):
    L = layout(s); r = TL.analyse(camera(render(L), s)); fp += len(r.flagged); words += len(r.words); pages += bool(r.flagged)
    for i in r.flagged: print("  FP", s, r.words[i].box, r.words[i].reasons(), {k: round(v, 1) for k, v in r.words[i].scores.items()})
print(f"camera clean, {N} pages: {fp} flagged of {words} words, {pages} pages with a flag")
for kind, amounts in (("shift", (0.75, 1.5, 3)), ("tilt", (1, 2, 4)), ("size", (0.04, 0.08))):
    for a in amounts:
        found = other = 0
        for s in range(N):
            L = layout(s); f = int(np.random.default_rng(s).integers(len(L["items"])))
            r = TL.analyse(camera(render(L, f, kind, a), s))
            # the forged word's box moves with the camera warp: match by the analysed words near it instead
            m = camera(render({**L, "items": [L["items"][f]]}), s)
            ys, xs = np.nonzero(m[..., 0] < 120)
            h = hit(r, (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
            found += bool(h); other += len(r.flagged) - len(h)
        print(f"camera {kind} {a}: found {found}/{N}, other flags {other}")
