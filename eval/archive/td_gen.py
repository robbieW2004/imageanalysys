import numpy as np, cv2 as cv
def docucolor_grid(minute, hour, day, month, year, serial):
    g = np.zeros((8, 15), int)
    vals = {2: minute, 5: hour, 6: day, 7: month, 8: year % 100, 11: serial[2], 12: serial[1], 13: serial[0], 15: 0}
    for c, v in vals.items():
        for k in range(7):
            g[1 + k, c - 1] = (v >> (6 - k)) & 1
    for r in range(1, 8):
        if g[r, 1:].sum() % 2 == 0: g[r, 0] = 1
    for c in range(15):
        if g[1:, c].sum() % 2 == 0: g[0, c] = 1
    return g
def page(rng, dpi=600, size_in=(3.0, 2.5), text=True, dots=True, grid=None, pitch_mm=1.0, period=(20, 12), yellow=40, rot=0.0, dot_mm=0.1, extra_yellow=False):
    H, W = int(size_in[1] * dpi), int(size_in[0] * dpi)
    img = np.zeros((H, W, 3), np.uint8); img[:] = (238, 243, 246)  # BGR, slightly warm paper
    if text:
        for y in range(int(0.2 * dpi), H - 40, int(0.18 * dpi)):
            s = "".join(rng.choice(list("abcdefghij klmnopqrstuvwxyz0123456789"), 40))
            cv.putText(img, s, (40, y), cv.FONT_HERSHEY_SIMPLEX, dpi / 600 * 1.3, (30, 30, 30), max(1, dpi // 300), cv.LINE_AA)
    if extra_yellow:
        cv.rectangle(img, (int(0.3 * dpi), int(0.3 * dpi)), (int(1.5 * dpi), int(0.45 * dpi)), (90, 240, 250), -1)  # highlighter
        for _ in range(40):  # stray specks
            x, y = rng.integers(0, W), rng.integers(0, H); cv.circle(img, (int(x), int(y)), 1, (200, 240, 246), -1)
    img = img.astype(np.float32)
    if dots:
        p = pitch_mm / 25.4 * dpi
        r = dot_mm / 25.4 * dpi / 2
        th = np.deg2rad(rot); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        ox, oy = rng.uniform(0, p * period[0]), rng.uniform(0, p * period[1])
        lay = np.zeros((H, W), np.float32)
        S = 4
        big = np.zeros((H, W), np.uint8)
        D = max(H, W)
        for ty in range(-int(D / p / period[1]) - 3, int(D / p / period[1]) + 3):
            for tx in range(-int(D / p / period[0]) - 3, int(D / p / period[0]) + 3):
                for (gy, gx) in zip(*np.nonzero(grid)):
                    cx, cy = (tx * period[0] + gx) * p, (ty * period[1] + gy) * p
                    x, y = R @ np.array([cx, cy]) + (ox + W / 2, oy + H / 2)
                    if 0 <= x < W and 0 <= y < H:
                        cv.circle(big, (int(round(x * S)), int(round(y * S))), max(1, int(round(r * S))), 255, -1, shift=2)
        lay = big.astype(np.float32) / 255
        # yellow ink lowers blue only
        img[..., 0] -= yellow * lay
    return img
def scan(img, rng, blur=0.8, noise=2.0, q=90):
    out = cv.GaussianBlur(img, (0, 0), blur) + rng.normal(0, noise, img.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if q: out = cv.imdecode(cv.imencode(".jpg", out, [cv.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return out
