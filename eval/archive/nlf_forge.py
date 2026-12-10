import sys, glob, cv2 as cv, numpy as np
sys.path.insert(0, sys.argv[1]); import nlf_lib as L
files = sorted(glob.glob(sys.argv[1] + '/cam/real/*.jpg'))
rng = np.random.default_rng(0)
def q(img, qq=int(__import__("os").environ.get("Q","92"))): return cv.imdecode(cv.imencode('.jpg', img, [cv.IMWRITE_JPEG_QUALITY, qq])[1], 1)
res = {}
for i, f in enumerate(files[::3]):
    img = cv.imread(f); h, w = img.shape[:2]
    if min(h, w) < 1200: continue
    s = 512; y0, x0 = (h - s) // 2, (w - s) // 2
    donor = cv.imread(files[(i * 7 + 5) % len(files)])
    dh, dw = donor.shape[:2]
    cases = {}
    a = img.copy(); a[y0:y0+s, x0:x0+s] = donor[(dh-s)//2:(dh+s)//2, (dw-s)//2:(dw+s)//2]; cases['donor'] = a
    b = img.astype(np.float32); b[y0:y0+s, x0:x0+s] += rng.normal(0, 1.5, (s, s, 3)); cases['noise1.5'] = np.clip(b, 0, 255).astype(np.uint8)
    c = img.copy(); c[y0:y0+s, x0:x0+s] = cv.GaussianBlur(img, (0, 0), 1.0)[y0:y0+s, x0:x0+s]; cases['blur1'] = c
    d = img.copy(); small = cv.resize(img, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA); up = cv.resize(small, (w, h), interpolation=cv.INTER_CUBIC); d[y0:y0+s, x0:x0+s] = up[y0:y0+s, x0:x0+s]; cases['upscale2'] = d
    for k, im in cases.items():
        r = L.analyse(q(im)); dd = r['d']; B = 32
        ins = dd[(y0+64)//B:(y0+s-64)//B, (x0+64)//B:(x0+s-64)//B]
        res.setdefault(k, []).append(np.nanmedian(ins))
    print(f.split('/')[-1][:24].ljust(24), ' '.join(f"{k} {res[k][-1]:+.2f}" for k in res), flush=True)
for k, v in res.items(): v = np.array(v); print(k, 'median', np.nanmedian(v).round(2), '|d|>0.7 share', (np.abs(v) > 0.7).mean().round(2))
