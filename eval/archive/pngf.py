import sys, glob, io, zlib, struct, numpy as np, cv2 as cv
from PIL import Image
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import stego_file as SF
def filters(data):
    p = 8; idat = []; ihdr = None
    while p + 8 <= len(data):
        L, t = struct.unpack(">I4s", data[p:p+8]); body = data[p+8:p+8+L]
        if t == b"IHDR": ihdr = struct.unpack(">IIBBBBB", body[:13])
        if t == b"IDAT": idat.append(body)
        p += 12 + L
    raw = zlib.decompress(b"".join(idat)); w, h, d, c, _, _, il = ihdr
    rows = SF._png_rows(w, h, d, c, il); bpp = max(1, SF._PNG_CHANNELS[c] * d // 8)
    ft = []; pos = 0; prev = None; recon_prev = np.zeros(rows[0] - 1, np.int64); agree = 0
    for r in rows:
        f = raw[pos]; line = np.frombuffer(raw[pos+1:pos+r], np.uint8).astype(np.int64); pos += r; ft.append(f)
        # unfilter to get the actual row
        cur = line.copy()
        if f == 1:
            for i in range(bpp, len(cur)): cur[i] = (cur[i] + cur[i-bpp]) & 255
        elif f == 2: cur = (cur + recon_prev) & 255
        elif f == 3:
            for i in range(len(cur)): cur[i] = (cur[i] + ((cur[i-bpp] if i >= bpp else 0) + recon_prev[i]) // 2) & 255
        elif f == 4:
            for i in range(len(cur)):
                a = cur[i-bpp] if i >= bpp else 0; b = recon_prev[i]; cc = recon_prev[i-bpp] if i >= bpp else 0
                pp = a + b - cc; pa, pb, pc = abs(pp-a), abs(pp-b), abs(pp-cc)
                cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else cc)) & 255
        # MSAD choice
        x = cur; a = np.r_[np.zeros(bpp, np.int64), x[:-bpp]]; b = recon_prev; cc = np.r_[np.zeros(bpp, np.int64), recon_prev[:-bpp]]
        pp = a + b - cc; pa, pb, pc = abs(pp-a), abs(pp-b), abs(pp-cc); pr = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, cc))
        cands = [x, (x - a) & 255, (x - b) & 255, (x - (a + b) // 2) & 255, (x - pr) & 255]
        cost = [np.sum(np.where(v < 128, v, 256 - v)) for v in cands]
        agree += int(np.argmin(cost) == f); recon_prev = cur
    return np.bincount(ft, minlength=5), agree / len(rows)
files = sorted(glob.glob(sys.argv[1] + "/cam/real/*.jpg"))[:4]
for f in files:
    img = cv.resize(cv.imread(f), (256, 192), interpolation=cv.INTER_AREA)
    for name, data in (("cv2", cv.imencode(".png", img)[1].tobytes()),
                       ("PIL", (lambda b: (Image.fromarray(img[..., ::-1]).save(b, "PNG"), b.getvalue())[1])(io.BytesIO())),
                       ("PIL opt", (lambda b: (Image.fromarray(img[..., ::-1]).save(b, "PNG", optimize=True), b.getvalue())[1])(io.BytesIO()))):
        hist, agree = filters(data); print(name.ljust(8), hist, round(agree, 2))
