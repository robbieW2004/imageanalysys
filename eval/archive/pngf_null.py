import sys, glob, io, numpy as np, cv2 as cv
from PIL import Image
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import stego_file as SF
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))
hits = n = 0
for i, f in enumerate(files):
    img = cv.imread(f); s = 768 / max(img.shape[:2]); img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    if i % 5 == 0: img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    encs = [cv.imencode(".png", img)[1].tobytes()]
    pil = Image.fromarray(img if img.ndim == 2 else img[..., ::-1])
    for kw in ({}, {"optimize": True}, {"compress_level": 1}):
        b = io.BytesIO(); pil.save(b, "PNG", **kw); encs.append(b.getvalue())
    b = io.BytesIO(); pil.convert("P", palette=Image.ADAPTIVE).save(b, "PNG"); encs.append(b.getvalue())
    for d in encs:
        n += 1; r = SF.analyse_bytes(d)
        h = [x for x in r.findings if x.title.startswith("Message in the row filter")]
        if h: hits += 1; print("FP", f, h[0].detail[:100])
print("encodings", n, "filter message findings", hits)
