"""Convert Noiseprint TF1 checkpoints to folded float32 .npz weights."""
import os, sys, glob, numpy as np, tensorflow as tf
EPS = 1e-5  # _bnorm_epsilon in the original network.py
nets = sys.argv[1]
for d in sorted(glob.glob(os.path.join(nets, "net_jpg*"))):
    r = tf.train.load_checkpoint(os.path.join(d, "model"))
    shapes = r.get_variable_to_shape_map()
    out = {}
    for i in range(17):
        w = r.get_tensor(f"level_{i}/conv/weights").astype(np.float64)  # h,w,in,out
        b = r.get_tensor(f"level_{i}/bias/beta").astype(np.float64)
        if f"level_{i}/bn/gamma" in shapes:
            g = r.get_tensor(f"level_{i}/bn/gamma").astype(np.float64)
            m = r.get_tensor(f"level_{i}/bn/moving_mean").astype(np.float64)
            v = r.get_tensor(f"level_{i}/bn/moving_variance").astype(np.float64)
            s = g / np.sqrt(v + EPS)
            w = w * s
            b = b - m * s
        out[f"level_{i}_w"] = np.ascontiguousarray(w.transpose(3, 2, 0, 1)).astype(np.float32)
        out[f"level_{i}_b"] = b.astype(np.float32)
    np.savez(d + ".npz", **out)
print("converted", len(glob.glob(os.path.join(nets, "*.npz"))))
