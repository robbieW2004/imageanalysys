import sys, time, glob
sys.path.insert(0, "/home/user/imageanalysys")
import cv2 as cv, numpy as np
from gui.sherloq_app.core import copymove as C
from cm_diag2 import forge
files=sorted(glob.glob("cam/real/*.jpg"))[int(sys.argv[1])::int(sys.argv[2])]
rng=np.random.default_rng(int(sys.argv[1])+11)
for f in files:
    t0=time.time(); img=cv.imread(f); 
    s=(C.WORK_PIXELS/(img.shape[0]*img.shape[1]))**.5
    img=cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA) if s<1 else img
    h,w=img.shape[:2]
    t=time.time(); cm=C.analyse(img); dt=time.time()-t
    clean=cm.mask().mean()
    size=int(rng.choice([64,96,128])); angle=float(rng.choice([0,0,10,30,60,90,180])); scale=float(rng.choice([1.0,1.0,1.05])); q=int(rng.choice([95,85,75]))
    while True:
        y0,x0,y1,x1=rng.integers(20,h-size-20),rng.integers(20,w-size-20),rng.integers(20,h-size-20),rng.integers(20,w-size-20)
        if max(abs(y1-y0),abs(x1-x0))>size*1.5: break
    fake,gt,M=forge(img,y0,x0,y1,x1,size,angle,scale)
    _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,q]); fake=cv.imdecode(b,1)
    cm2=C.analyse(fake); m2=cm2.mask()
    src=np.zeros_like(gt); src[y0:y0+size,x0:x0+size]=True
    tex=cv.resize(cm2.valid.astype(np.uint8),(w,h),interpolation=cv.INTER_NEAREST)[gt].mean()
    other=(m2&~cv.dilate(gt.astype(np.uint8),np.ones((40,40))).astype(bool)&~cv.dilate(src.astype(np.uint8),np.ones((40,40))).astype(bool)).mean()
    print(f"{f.split('/')[-1][:24]:24s} clean {clean*100:5.2f}% | s{size} a{angle:3.0f} x{scale} q{q} hit {m2[gt].mean():.2f} src {m2[src].mean():.2f} tex {tex:.2f} other {other*100:.2f}% pairs {len(cm2.pairs)} {[round(abs(p.angle)) for p in cm2.pairs][:4]} {dt:.1f}s tot {time.time()-t0:.0f}s", flush=True)
