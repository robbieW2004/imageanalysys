import numpy as np, cv2 as cv, skimage.data as d
from gui.sherloq_app.bench.forge import jpeg
from gui.sherloq_app.core.jpeg import loss_curve

def fold(gray):
    g = gray.astype(np.float64)
    dx = np.abs(np.diff(g, axis=1)).mean(axis=0)  # boundary between col x and x+1
    dy = np.abs(np.diff(g, axis=0)).mean(axis=1)
    fx = np.array([dx[k::8].mean() for k in range(8)])
    fy = np.array([dy[k::8].mean() for k in range(8)])
    return fy, fx

def grid(gray):
    fy, fx = fold(gray)
    oy, ox = (int(np.argmax(fy)) + 1) % 8, (int(np.argmax(fx)) + 1) % 8
    sy = fy.max() / np.median(fy); sx = fx.max() / np.median(fx)
    return (oy, ox), (round(sy, 3), round(sx, 3))

img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
g = lambda im: cv.cvtColor(im, cv.COLOR_BGR2GRAY)
print("png", grid(g(img)))
print("q80", grid(g(jpeg(img, 80))))
c = jpeg(img, 80)[3:, 5:]
print("q80 crop(3,5) png", grid(g(c)))
print("q80 crop(3,5) then q90", grid(g(jpeg(c, 90))))
print("q80 crop(3,5) then q95", grid(g(jpeg(c, 95))))
print("q95 no crop", grid(g(jpeg(img, 95))))
# double compression dips
for q1, q2 in [(60, 90), (75, 90), (85, 95), (90, 75)]:
    x = jpeg(jpeg(img, q1), q2)
    cc = loss_curve(x, normalize=False)
    ratios = [(q, round(min(cc[q-2], cc[q]) / cc[q-1], 2)) for q in range(2, 100)]
    top = sorted(ratios, key=lambda t: -t[1])[:3]
    print(f"double {q1}->{q2}", top)
