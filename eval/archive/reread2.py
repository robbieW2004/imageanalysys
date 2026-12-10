import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hidden_codes as Hc, hide as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
bar=cv.barcode.BarcodeDetector()
def scale_of(img,text):
    for s0 in (1.0,0.5,0.25):
        z=img if s0==1 else cv.resize(img,None,fx=s0,fy=s0,interpolation=cv.INTER_AREA)
        ok,t,_,_=bar.detectAndDecodeWithType(z)
        if ok and text in t: return s0
def reread(img,text,pts):
    s0=scale_of(img,text)
    h,w=img.shape[:2]; x0,y0=pts.min(0); x1,y1=pts.max(0); p=0.6*max(x1-x0,y1-y0)
    c=img[int(max(0,y0-p)):int(min(h,y1+p)),int(max(0,x0-p)):int(min(w,x1+p))]
    hits=[]
    for s in (s0, s0*0.9, s0*1.1, s0*0.8):
        z=cv.resize(c,None,fx=s,fy=s,interpolation=cv.INTER_AREA if s<1 else cv.INTER_LINEAR)
        try: ok,t,_,_=bar.detectAndDecodeWithType(z)
        except cv.error: ok=False
        hits.append(bool(ok) and text in t)
    return hits
im=cv.imread(S+'/cam/real/Olympus_C40Z.jpg'); d=Hc._Detectors()
for x in (cv.resize(im,(1600,1200),interpolation=cv.INTER_AREA),im):
    for k,t,p in d.run(x): print('false',t,reread(x,t,p))
covers=sorted(glob.glob(S+'/cam/real/*.jpg'))[:8]
for i,f in enumerate(covers):
    c=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA)
    for mod,hgt in ((3,100),(4,140),(6,200)):
        m,dig=H.ean13_mask('590123412345'[:12],mod,hgt)
        o=H.hide_mask_in_plane(c,m,'Red',0,100+i*20,100+i*30,False)
        v=((o[:,:,2]&1)*255).astype(np.uint8)
        for k,t,p in d.run(v): print('true',mod,t,reread(v,t,p))
        plain=c.copy(); plain[100:100+m.shape[0],200:200+m.shape[1]]=np.where(m[...,None],20,235)
        for k,t,p in d.run(plain): print('plain',mod,t,reread(plain,t,p))
