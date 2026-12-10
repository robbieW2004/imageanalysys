import numpy as np, cv2 as cv, skimage.data as d
from gui.sherloq_app.bench.forge import jpeg
K = np.array([[-0.25, 0.5, -0.25], [0.5, 0, 0.5], [-0.25, 0.5, -0.25]])
def pmap(g):
    g = g.astype(np.float64)
    e = g - cv.filter2D(g, -1, K, borderType=cv.BORDER_REFLECT)
    return np.exp(-(e ** 2) / 1.0)  # lambda=1, sigma=1, tau=2 (Kirchner 2008)
def spectrum(g, axis):
    p = pmap(g)
    p = p - p.mean()
    prof = p.mean(axis=axis)  # project to 1D: periodicity along the other axis
    prof = prof - prof.mean()
    n = len(prof)
    w = np.hanning(n)
    f = np.abs(np.fft.rfft(prof * w))
    freqs = np.fft.rfftfreq(n)
    return freqs, f
def peak(g, axis):
    freqs, f = spectrum(g, axis)
    keep = freqs > 0.02
    # ignore JPEG block harmonics k/8
    for k in range(1, 5):
        keep &= np.abs(freqs - k / 8) > 2.0 / len(freqs) / 2
    ff, mag = freqs[keep], f[keep]
    i = int(np.argmax(mag))
    return round(float(ff[i]), 4), round(float(mag[i] / np.median(mag)), 1)
for name in ["astronaut", "coffee", "chelsea"]:
    img = cv.cvtColor(getattr(d, name)(), cv.COLOR_RGB2GRAY)
    print(name, "orig", peak(img, 0), peak(img, 1))
    for s in [0.8, 1.25, 1.5, 2.0, 1.1]:
        r = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_LINEAR)
        rj = jpeg(r, 90)
        print(f"   x{s}", peak(r, 0), peak(r, 1), " jpeg90:", peak(rj, 0), peak(rj, 1))
