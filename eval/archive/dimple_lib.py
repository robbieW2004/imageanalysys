import numpy as np, cv2 as cv, sys
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core.jpeg import get_tables

def _blocks(x):
    h, w = x.shape
    return x.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)

def _unblocks(b):
    n, m = b.shape[:2]
    return b.transpose(0, 2, 1, 3).reshape(n * 8, m * 8)

C = cv.dct(np.eye(8), flags=cv.DCT_ROWS).T  # C[u, x]
def dct2(b): return np.einsum("ux,...xy,vy->...uv", C, b, C)
def idct2(c): return np.einsum("ux,...uv,vy->...xy", C, c, C)

def camera_jpeg(bgr, quality=90, mode="floor"):
    """Encode and decode with directed rounding in the quantizer."""
    h, w = (s // 8 * 8 for s in bgr.shape[:2])
    ycc = cv.cvtColor(bgr[:h, :w], cv.COLOR_BGR2YCrCb).astype(np.float64) - 128
    t = get_tables(quality)
    out = np.empty_like(ycc)
    op = {"floor": np.floor, "ceil": np.ceil, "round": np.round}.get(mode)
    for ch in range(3):
        q = t[:, :, 0 if ch == 0 else 1]
        c = dct2(_blocks(ycc[:, :, ch]))
        if mode.startswith("dct"):
            k = np.round({"dctfloor": np.floor, "dctceil": np.ceil}[mode](c) / q)
        else:
            k = op(c / q)
        out[:, :, ch] = _unblocks(idct2(k * q))
    out = np.clip(np.round(out + 128), 0, 255).astype(np.uint8)
    return cv.cvtColor(out, cv.COLOR_YCrCb2BGR)
