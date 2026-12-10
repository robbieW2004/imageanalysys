import sys, time, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import distortion as LD
W, H = 4000, 3000
C = (W / 2, H / 2); SC = np.hypot(W, H) / 2

def segment(rng, length, far=True):
    """Undistorted straight segment, placed away from the centre when far."""
    while True:
        a = rng.uniform([0.05 * W, 0.05 * H], [0.95 * W, 0.95 * H])
        ang = rng.uniform(0, np.pi)
        b = a + length * np.array([np.cos(ang), np.sin(ang)])
        if 0.03 * W < b[0] < 0.97 * W and 0.03 * H < b[1] < 0.97 * H:
            mid = (a + b) / 2
            if not far or np.hypot(*(mid - C)) / SC > 0.45:
                return a, b

def clicks(a, b, n, k, rng, sd=1.0, shift=(0, 0)):
    t = np.linspace(0, 1, n)[:, None]
    p = a + t * (b - a)
    d = LD.distort(p, k, C, SC) + np.asarray(shift)
    return [tuple(q) for q in d + rng.normal(0, sd, d.shape)]

def main():
    N = int(sys.argv[1]); t0 = time.time()
    for k_true in (-0.08, -0.2):
        false = genuine = 0; errs = []; bins = {}; straight = 0
        for s in range(N):
            rng = np.random.default_rng(s)
            edges = []
            for _ in range(5):
                a, b = segment(rng, rng.uniform(800, 2000))
                edges.append(LD.Edge(clicks(a, b, 7, k_true, rng)))
            r = LD.check(edges, W, H)
            false += len(r.flagged); genuine += 5; errs.append(r.k - k_true)
            a, b = segment(rng, rng.uniform(800, 2000))
            src_shift = rng.uniform(-0.4, 0.4, 2) * [W, H]
            moved = [tuple(q) for q in (np.array(clicks(a + src_shift, b + src_shift, 7, k_true, rng)) - src_shift)]
            r2 = LD.check(edges + [LD.Edge(moved)], W, H)
            key = min(int(np.hypot(*src_shift) / SC / 0.2), 3)
            bins.setdefault(key, [0, 0]); bins[key][0] += 5 in r2.flagged; bins[key][1] += 1
            flat = clicks(a, b, 7, 0.0, rng)  # from a photo without distortion (or corrected)
            straight += 5 in LD.check(edges + [LD.Edge(flat)], W, H).flagged
        txt = ", ".join(f"moved {k*0.2:.1f} to {(k+1)*0.2:.1f} half diagonals: {v[0]}/{v[1]}" for k, v in sorted(bins.items()))
        print(f"k {k_true}: combined k error median {np.median(np.abs(errs)):.4f}; genuine edges flagged {false}/{genuine}; {txt}; undistorted edge found {straight}/{N}  {time.time()-t0:.0f}s")

if __name__ == '__main__':
    main()
