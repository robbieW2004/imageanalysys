import sys, glob, numpy as np, cv2 as cv
from PIL import Image
sys.path.insert(0, sys.argv[1])
from cs_proto import resid
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
for f in files[2:3] + files[30:33]:
    rgb = np.asarray(Image.open(f).convert("RGB"))[:800, :1000].astype(np.float64)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cb = -0.168736 * R - 0.331264 * G + 0.5 * B
    clip = cv.dilate(((rgb <= 1) | (rgb >= 254)).any(2).astype(np.uint8), np.ones((5, 5)))
    r = resid(cb, "fancy", (0, 0))
    ok = clip[8:-8, 8:-8] == 0
    rr = r[8:-8, 8:-8]
    print(f.split("/")[-1], "clip share", clip.mean().round(3), "resid rms unclipped", np.sqrt((rr[ok] ** 2).mean()).round(3), "clipped", np.sqrt((rr[~ok] ** 2).mean()).round(3) if (~ok).any() else None, "pct", np.percentile(np.abs(rr[ok]), [50, 90, 99, 99.9]).round(2))
    # PIL direct YCbCr decode
    im = Image.open(f); im.draft("YCbCr", im.size)
    ycc = np.asarray(im)[:800, :1000, 1].astype(np.float64)
    r2 = resid(ycc, "fancy", (0, 0)); print("   direct YCbCr decode resid", np.sqrt((r2[8:-8, 8:-8] ** 2).mean()).round(3))
