import sys, io, time; S=sys.argv[1]
import numpy as np, cv2 as cv, skimage.data as sd
from PIL import Image
from gui.sherloq_app.core import stego_visual as V
def src_of(pil):
    b = io.BytesIO(); pil.save(b, "PNG"); p = S + "/stegofiles/t.png"; open(p, "wb").write(b.getvalue())
    return V.load(p, None)
for n in ("astronaut", "coffee", "chelsea", "camera", "page", "text", "logo", "horse", "checkerboard"):
    im = getattr(sd, n)()
    if im.dtype == bool: im = im.astype(np.uint8) * 255
    t = time.time(); r = V.analyse(src_of(Image.fromarray(im))); print(n, r.findings[:1], round(time.time() - t, 2))
bg = np.full((300, 500, 3), 200, np.uint8)
cv.putText(bg, "SECRET", (40, 180), cv.FONT_HERSHEY_SIMPLEX, 3, (201, 201, 201), 8)
r = V.analyse(src_of(Image.fromarray(bg))); print("faint", r.findings, r.faint_boxes[:3])
rc = V.random_colors(src_of(Image.fromarray(bg))); print("random map distinct", len(np.unique(rc.reshape(-1, 3), axis=0)))
rgba = np.dstack([cv.cvtColor(sd.astronaut(), cv.COLOR_RGB2RGBA)[:, :, :3], np.zeros((512, 512), np.uint8)]); rgba[:256, :, 3] = 255
r = V.analyse(src_of(Image.fromarray(rgba, "RGBA"))); print("alpha", r.findings)
icon = np.zeros((64, 64, 4), np.uint8); cv.circle(icon, (32, 32), 20, (255, 0, 0, 255), -1)
r = V.analyse(src_of(Image.fromarray(icon, "RGBA"))); print("icon", r.findings)
pal = Image.fromarray(sd.astronaut()).quantize(64); idx = np.asarray(pal).copy(); p = pal.getpalette()[:192]; p += p[:3] * 1; pal2 = Image.fromarray(idx, "P"); idx2 = idx.copy(); idx2[100:200, 100:300][idx2[100:200, 100:300] == 0] = 64
pal2 = Image.fromarray(idx2, "P"); pal2.putpalette(p + [0] * (768 - len(p)))
r = V.analyse(src_of(pal2)); print("palette", r.findings)
r = V.analyse(src_of(pal)); print("palette clean", r.findings)
big = cv.imread(S + "/big12mp.jpg"); t = time.time(); r = V.analyse(V.Source(cv.resize(big, None, fx=2, fy=2))); print("48MP", time.time() - t, r.findings)
