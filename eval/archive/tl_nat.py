import sys, glob, time, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import textlines as TL
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))[::3]
t = time.time(); n = fl = 0; ws = 0
for f in files:
    img = cv.imread(f); s = 1600 / max(img.shape[:2])
    if s < 1: img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    r = TL.analyse(img); n += bool(r.flagged); fl += len(r.flagged); ws += len(r.words)
print(f"natural photos: {n}/{len(files)} with a flag, {fl} flags, {ws} 'words' found, {time.time()-t:.0f}s")
