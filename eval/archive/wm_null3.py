import sys, glob, numpy as np, cv2 as cv
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import invisible_wm as W
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
found = notes = 0; ex = []
for i, f in enumerate(files):
    img = cv.imread(f); size = [512, 768, 1024, 1344][i % 4]
    s = size / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    if i % 2: img = cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])[1], 1)
    c = W.analyse(img); found += c.found; notes += bool(c.notes)
    if c.found: print(f, img.shape, c.length, c.known, c.cropped, max(c.scores.values()))
    g = c.residue; k = int(g.argmax()); ex.append(W.residue_excess(g, *divmod(k, 8)))
print(len(files), "found", found, "residue notes", notes, "max excess", np.round(np.sort(ex)[-5:], 3))
