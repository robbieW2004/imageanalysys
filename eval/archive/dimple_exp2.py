import sys; S = sys.argv[1]; sys.path.insert(0, S)
import numpy as np, cv2 as cv
from dimple_lib import camera_jpeg
big = cv.imread(S + "/big12mp.jpg")
src = cv.resize(big, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
print("src", src.shape)
T = 4
def tmap(img):
    g = img.astype(np.float32).mean(2)
    h, w = g.shape[0] // 8 * 8, g.shape[1] // 8 * 8
    r = (g - cv.blur(g, (3, 3), borderType=cv.BORDER_REFLECT)) * 9 / 8
    r = np.clip(r[:h, :w], -T, T)
    b = r.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    x = b - b.mean(1, keepdims=True)
    t = x.mean(0) / (x.std(0) / np.sqrt(len(x)))
    return t.reshape(8, 8)
def show(name, img):
    t = tmap(img); a = np.abs(t).ravel(); o = np.argsort(a)[::-1]
    print(f"{name:28s} best {divmod(o[0],8)} t={t.ravel()[o[0]]:7.1f} second {a[o[1]]:5.1f} median {np.median(a):4.1f}")
show("png source", src)
_, e = cv.imencode(".jpg", src, [cv.IMWRITE_JPEG_QUALITY, 90]); show("libjpeg 90", cv.imdecode(e, 1))
for m in ("dctfloor", "dctceil"):
    for q in (75, 90, 98):
        j = camera_jpeg(src, q, m); show(f"{m} {q}", j)
j = camera_jpeg(src, 90, "dctfloor")
show("cropped 3,5", j[3:, 5:])
show("resized 0.9", cv.resize(j, None, fx=0.9, fy=0.9, interpolation=cv.INTER_AREA))
for q in (95, 90, 80):
    _, e = cv.imencode(".jpg", j, [cv.IMWRITE_JPEG_QUALITY, q]); show(f"dimpled then libjpeg {q}", cv.imdecode(e, 1))
