import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import provenance as PV
files = sorted(glob.glob("cam/real/*.jpg"))
idx_files, held = files[:70], files[70:]
t = time.time(); index = PV.index(idx_files); print(f"indexed {len(index)} in {time.time()-t:.1f}s", flush=True)
rng = np.random.default_rng(0)
ranks, negs, inl_pos = [], [], []
frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else len(held)):
    host = PV.read(held[i]); dpath = idx_files[rng.integers(len(idx_files))]; donor = PV.read(dpath)
    H, W = host.shape[:2]; dh, dw = donor.shape[:2]
    s = int(frac * dw); x, y = rng.integers(0, dw - s), rng.integers(0, dh - s)
    patch = donor[y:y + s, x:x + s]
    sc = rng.uniform(0.6, 1.4) * W / dw; ang = rng.uniform(-20, 20)
    M = cv.getRotationMatrix2D((s / 2, s / 2), ang, sc); n = int(s * sc)
    M[:, 2] += n / 2 - s / 2
    warped = cv.warpAffine(patch, M, (n, n)); mask = cv.warpAffine(np.full((s, s), 255, np.uint8), M, (n, n)) > 128
    px, py = rng.integers(0, W - n), rng.integers(0, H - n)
    comp = host.copy(); region = comp[py:py + n, px:px + n]; region[mask] = warped[mask]
    comp = cv.imdecode(cv.imencode(".jpg", comp, [cv.IMWRITE_JPEG_QUALITY, 85])[1], 1)
    q = PV.extract(comp, (px, py, n, n))
    res = PV.search(q, index, min_inliers=4)
    names = [m.path for m in res]
    rank = names.index(dpath) + 1 if dpath in names else 0
    ranks.append(rank); inl_pos.append(res[0].inliers if rank == 1 else 0)
    # negative: region of an unindexed photo
    q2 = PV.extract(host, (rng.integers(0, W - n), rng.integers(0, H - n), n, n))
    r2 = PV.search(q2, index, min_inliers=4)
    negs.append(r2[0].inliers if r2 else 0)
    g = cv.cvtColor(patch, cv.COLOR_BGR2GRAY); tex = cv.Laplacian(cv.GaussianBlur(g, (0, 0), 2), cv.CV_32F).std()
    full = PV.extract(donor)
    qd = PV.extract(donor, (x, y, s, s))
    self_m = PV.match(qd, full, "", 4)
    if rank == 0:
        cand = index[dpath]
        m = cv.BFMatcher(cv.NORM_L2).knnMatch(q.descriptors, cand.descriptors, k=2)
        for ratio in (0.8, 0.9):
            good = [a for a, b in m if a.distance < ratio * b.distance]
            qq = q.points[[g.queryIdx for g in good]]; dd = cand.points[[g.trainIdx for g in good]]
            # expected location: donor patch area
            inside = (dd[:, 0] >= x) & (dd[:, 0] < x + s) & (dd[:, 1] >= y) & (dd[:, 1] < y + s)
            print(f"  ratio {ratio}: good {len(good)} landing in true donor box {inside.sum()}")
        np.savez(f"pv_miss_{i}.npz", qp=q.points, qd=q.descriptors, cp=cand.points, cd=cand.descriptors, box=[x, y, s], sc=sc, ang=ang)
    print(f"tex {tex:.1f} nq {len(q.points)} self {self_m.inliers if self_m else 0} ", end="")
    print(f"{i} region {n}px scale {sc*dw/W:.2f} ang {ang:+.0f} rank {rank} inl {res[0].inliers if res else 0} | neg best {negs[-1]} | {time.time()-t:.0f}s", flush=True)
ranks = np.array(ranks); negs = np.array(negs); inl = np.array(inl_pos)
for th in (8, 10, 12, 15, 20):
    print(f"threshold {th}: donor top1 found {np.mean((ranks == 1) & (inl >= th)):.2f}  negatives above {np.mean(negs >= th):.2f}")
