import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import provenance as PV
files = sorted(glob.glob("cam/real/*.jpg"))
idx_files, held = files[:70], files[70:]
t = time.time(); index = PV.index(idx_files); print(f"indexed {len(index)} in {time.time()-t:.1f}s", flush=True)
rng = np.random.default_rng(0)
ranks, negs, inl_pos, texs = [], [], [], []
frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
for i in range(len(held)):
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
    best = 0
    for _ in range(4):
        q2 = PV.extract(host, (rng.integers(0, W - n), rng.integers(0, H - n), n, n))
        r2 = PV.search(q2, index, min_inliers=4)
        best = max(best, r2[0].inliers if r2 else 0)
        negs.append(r2[0].inliers if r2 else 0)
    g = cv.cvtColor(patch, cv.COLOR_BGR2GRAY); tex = cv.Laplacian(cv.GaussianBlur(g, (0, 0), 2), cv.CV_32F).std(); texs.append(tex)
    print(f"tex {tex:.1f} {i} region {n}px scale {sc*dw/W:.2f} ang {ang:+.0f} rank {rank} inl {res[0].inliers if res else 0} | neg best {negs[-1]} | {time.time()-t:.0f}s", flush=True)
ranks = np.array(ranks); negs = np.array(negs); inl = np.array(inl_pos)
texs = np.array(texs)
for lo in (0, 1.5, 2.0):
    k = texs >= lo
    print(f"texture >= {lo}: n {k.sum()} found at 8: {np.mean((ranks[k] == 1) & (inl[k] >= 8)):.2f}")
for th in (6, 7, 8, 10, 12):
    print(f"threshold {th}: donor top1 found {np.mean((ranks == 1) & (inl >= th)):.2f}  negatives above {np.mean(negs >= th):.2f}")
