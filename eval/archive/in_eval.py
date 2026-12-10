import sys, numpy as np
NSEG = int(sys.argv[1]) if len(sys.argv) > 1 else 3
LEN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import intrinsics as I
from gui.sherloq_app.core.geometry import Segment
def rot(rng):
    yaw = rng.uniform(20, 70) * np.pi / 180 * rng.choice([-1, 1]); pitch = rng.uniform(-25, 10) * np.pi / 180; roll = rng.uniform(-5, 5) * np.pi / 180
    Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry
def scene(rng, W, H, f, pp, noise, nseg=3, length=0.25):
    R = rot(rng); K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1]])
    dirs = []
    for k in range(3):
        segs = []
        tries = 0
        while len(segs) < nseg and tries < 500:
            tries += 1
            # random 3D point in front, segment along axis k
            X = np.array([rng.uniform(-6, 6), rng.uniform(-3, 3), rng.uniform(8, 25)])
            d = R @ np.eye(3)[k]
            L = rng.uniform(1, 4)
            P = np.array([X, X + L * d])
            if (P[:, 2] < 1).any(): continue
            uv = (K @ P.T).T; uv = uv[:, :2] / uv[:, 2:]
            if not ((uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)).all(): continue
            if np.linalg.norm(uv[1] - uv[0]) < length * min(W, H) * 0.4: continue
            uv = uv + rng.normal(0, noise, uv.shape)
            segs.append(Segment(tuple(uv[0]), tuple(uv[1]), 2 * noise))
        dirs.append(I.Direction(segs, "xyz"[k]))
    return dirs
if __name__ == '__main__':
    rng = np.random.default_rng(3)
    W, H = 4000, 3000
    for noise in (1.0, 2.0):
        for crop in (0.0, 0.25):
            ef, ep, flags, fl_short, fl_long, n, fail = [], [], 0, 0, 0, 0, 0
            for t in range(200):
                f = rng.uniform(0.6, 1.4) * W   # 
                f35 = f / np.hypot(W, H) * I.DIAG_35
                # crop: original frame W x H, keep the left/top (1-crop) part -> principal point at original centre
                w2, h2 = int(W * (1 - crop)), int(H * (1 - crop))
                pp = np.array([(W - 1) / 2, (H - 1) / 2])
                dirs = scene(rng, w2, h2, f, pp, noise, NSEG, LEN)
                if min(len(d.segments) for d in dirs) < NSEG: continue
                r = I.estimate(dirs, w2, h2, f35=f35, seed=t)
                n += 1
                if not r.ok: fail += 1; continue
                ef.append(abs(r.focal - f) / f); ep.append(np.linalg.norm(r.principal - pp) / np.hypot(w2, h2))
                flags += r.off_centre; fl_short += r.focal_verdict == "shorter"; fl_long += r.focal_verdict == "longer"
            print(f"noise {noise} crop {crop}: n {n} fail {fail} f err med {100*np.median(ef):.1f}% p90 {100*np.percentile(ef,90):.1f}% | pp err med {100*np.median(ep):.1f}% p90 {100*np.percentile(ep,90):.1f}% | off-centre flags {flags} focal longer {fl_long} shorter {fl_short}")
