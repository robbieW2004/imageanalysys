import sys, glob, numpy as np, cv2 as cv
from av_lib import *
files = sorted(glob.glob("cam/real/*.jpg"))
crop = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
for f in files:
    img = cv.imread(f); h, w = img.shape[:2]
    img = img[:int(h * crop), :int(w * crop)]
    dirs, L = detect(img)
    f35 = I.read_f35(f)
    r = I.estimate(dirs, img.shape[1], img.shape[0], f35=(f35 * 1.0) if f35 else None)
    n = [len(d.segments) for d in dirs]
    if r.ok:
        print(f"{f.split('/')[-1][:24]:24s} lines {len(L):4d} sets {n} free {int(r.free_centre)} f {r.focal:.0f}±{r.focal_sd:.0f} off {100*(r.centre_offset or 0):.1f}% tail {r.centre_tail} OFF {int(r.off_centre)} ratio {r.ratio if r.ratio is None else round(r.ratio,2)} {r.focal_verdict}", flush=True)
    else:
        print(f"{f.split('/')[-1][:24]:24s} lines {len(L):4d} sets {n} no solution", flush=True)
