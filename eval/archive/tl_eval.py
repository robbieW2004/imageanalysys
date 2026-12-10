import sys, time, numpy as np
sys.path.insert(0, "/home/user/imageanalysys"); sys.path.insert(0, sys.argv[1])
from tl_doc import layout, render, word_box
from gui.sherloq_app.core import textlines as TL

def hit(res, box):
    x, y, w, h = box
    out = []
    for i in res.flagged:
        bx, by, bw, bh = res.words[i].box
        if bx < x + w and x < bx + bw and by < y + h and y < by + bh:
            out.append(i)
    return out


def main():
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    t0 = time.time()
    fp = 0; words = 0; scales = []
    for s in range(N):
        for q in (None, 85):
            L = layout(s)
            r = TL.analyse(render(L, q=q))
            fp += len(r.flagged); words += len(r.words); scales.append([r.scale[f] for f in TL.FEATURES])
            if r.flagged and s < 4: print("FP", s, q, [(r.words[i].box, r.words[i].reasons()) for i in r.flagged][:3])
    print(f"clean: {fp} flagged words of {words}; scale median {np.median(scales, 0).round(3)}  {time.time()-t0:.0f}s")
    for kind, amounts in (("shift", (0.75, 1.5, 3)), ("tilt", (1, 2, 4)), ("dark", (20, 30)), ("blur", (0.5, 1.0)), ("size", (0.04, 0.08))):
        for a in amounts:
            for q in (None, 85):
                found = other = 0
                for s in range(N):
                    L = layout(s)
                    rng = np.random.default_rng(s)
                    f = int(rng.integers(len(L["items"])))
                    r = TL.analyse(render(L, f, kind, a, q=q))
                    h = hit(r, word_box(L, f))
                    found += bool(h); other += len(r.flagged) - len(h)
                print(f"{kind} {a} q{q}: found {found}/{N}, other flags {other}")

if __name__ == '__main__':
    main()
