import cv2 as cv, numpy as np, json, os, sys
from gui.sherloq_app.core import embedded as EM
from gui.sherloq_app.core.utility import exiftool_exe
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
R=json.load(open(S+'/emb_eval.json'))
os.makedirs(S+'/embfp',exist_ok=True); k=0
for n,r in R:
    if not isinstance(r,dict) or all(v=='same' for v in r['clean']): continue
    f=S+'/cam/real/'+n; main=cv.imread(f)
    for it in EM.find(f,exiftool_exe()):
        if it.image is None: continue
        c=EM.compare(main,it.image)
        if c.verdict=='same': continue
        print(n, '|', it.source, it.image.shape, main.shape, '|', c.verdict, round(c.similarity,3), round(c.changed,4), c.box)
        if k<12:
            h=240; a=cv.resize(main,(round(main.shape[1]*h/main.shape[0]),h)); e=it.image if it.image.ndim==3 else cv.cvtColor(it.image,cv.COLOR_GRAY2BGR); b=cv.resize(e,(round(e.shape[1]*h/e.shape[0]),h))
            d=(cv.resize(c.diff,(a.shape[1],h))*255).astype(np.uint8) if c.diff is not None else np.zeros((h,a.shape[1]),np.uint8)
            cv.imwrite(f'{S}/embfp/{k}.jpg',np.hstack([a,b,cv.cvtColor(d,cv.COLOR_GRAY2BGR)])); k+=1
