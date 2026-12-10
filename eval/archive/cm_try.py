import sys, glob, time
import cv2 as cv, numpy as np
import os; from cm_lib2 import detect
files = sorted(glob.glob("cam/real/*.jpg"))
rng = np.random.default_rng(1)
def forge(img, size=120, angle=0, scale=1.0):
    h, w = img.shape[:2]
    y0, x0 = rng.integers(0, h-size), rng.integers(0, w-size)
    while True:
        y1, x1 = rng.integers(0, h-size), rng.integers(0, w-size)
        if abs(y1-y0) > size or abs(x1-x0) > size: break
    patch = img[y0:y0+size, x0:x0+size].copy()
    if angle or scale != 1:
        M = cv.getRotationMatrix2D((size/2, size/2), angle, scale)
        patch = cv.warpAffine(patch, M, (size, size), borderMode=cv.BORDER_REFLECT)
    out = img.copy(); out[y1:y1+size, x1:x1+size] = patch
    gt = np.zeros((h, w), bool); gt[y1:y1+size, x1:x1+size] = True
    return out, gt
for f in files[:int(sys.argv[1])]:
    img = cv.imread(f)
    s = (1_000_000 / (img.shape[0]*img.shape[1])) ** 0.5
    img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    for angle in (0, 20):
        fake, gt = forge(img, 120, angle)
        _, buf = cv.imencode(".jpg", fake, [cv.IMWRITE_JPEG_QUALITY, 90]); fake = cv.imdecode(buf, 1)
        t = time.time(); m, aux = detect(fake); dt = time.time()-t
        inter = (m & gt).sum(); 
        print(f"{f.split('/')[-1][:28]:28s} a{angle:2d} hit {inter/gt.sum():.2f} fp {(m & ~gt).sum()/m.size*100:.2f}% {dt:.1f}s")
    t = time.time(); m, _ = detect(img); print(f"   clean fp {m.mean()*100:.2f}%")
