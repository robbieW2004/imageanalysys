import sys, glob, cv2 as cv, numpy as np
sys.path.insert(0, '/home/user/imageanalysys'); from gui.sherloq_app.core import nlf as N
T = float(sys.argv[2]); MINB = int(sys.argv[3])
def flags(d):
    m = (np.abs(np.nan_to_num(d)) > T).astype(np.uint8)
    n, lab, st, _ = cv.connectedComponentsWithStats(m, connectivity=4)
    keep = np.zeros_like(m, bool)
    for i in range(1, n):
        if st[i, 4] >= MINB: keep |= lab == i
    return keep
files = sorted(glob.glob(sys.argv[1] + '/cam/real/*.jpg'))
fp = []; 
for f in files:
    try: k = N.analyse(cv.imread(f)).flags != 0; fp.append(k.mean())
    except Exception as e: print('skip', f.split('/')[-1], e)
fp = np.array(fp); print('clean: images flagged', (fp > 0).mean().round(2), 'mean area', fp.mean().round(4))
rng = np.random.default_rng(0)
def q(img): return cv.imdecode(cv.imencode('.jpg', img, [cv.IMWRITE_JPEG_QUALITY, int(__import__('os').environ.get('Q','97'))])[1], 1)
hits = {}
for i, f in enumerate(files[::3]):
    img = cv.imread(f); h, w = img.shape[:2]
    if min(h, w) < 1200: continue
    s = 512; y0, x0 = (h - s) // 2, (w - s) // 2
    donor = cv.imread(files[(i * 7 + 5) % len(files)]); dh, dw = donor.shape[:2]
    cases = {}
    a = img.copy(); a[y0:y0+s, x0:x0+s] = donor[(dh-s)//2:(dh+s)//2, (dw-s)//2:(dw+s)//2]; cases['donor'] = a
    b = img.astype(np.float32); b[y0:y0+s, x0:x0+s] += rng.normal(0, 1.5, (s, s, 3)); cases['noise'] = np.clip(b, 0, 255).astype(np.uint8)
    c = img.copy(); c[y0:y0+s, x0:x0+s] = cv.GaussianBlur(img, (0, 0), 1.0)[y0:y0+s, x0:x0+s]; cases['blur'] = c
    for k, im in cases.items():
        fl = N.analyse(q(im)).flags != 0; B = 32
        ins = fl[y0//B+1:(y0+s)//B-1, x0//B+1:(x0+s)//B-1].mean()
        out = fl.copy(); out[y0//B-2:(y0+s)//B+2, x0//B-2:(x0+s)//B+2] = False
        hits.setdefault(k, []).append((ins, out.mean()))
for k, v in hits.items(): v = np.array(v); print(k, 'detected(>30% inside)', (v[:, 0] > .3).mean().round(2), 'inside mean', v[:, 0].mean().round(2), 'outside', v[:, 1].mean().round(3))
