import cv2 as cv, numpy as np, glob, sys, time
import cm_lib2 as L
from cm_diag2 import forge
files=sorted(glob.glob("cam/real/*.jpg"))
rng=np.random.default_rng(7)
MP=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
res=[]
for i,f in enumerate(files):
    img=cv.imread(f); s=(MP*1e6/(img.shape[0]*img.shape[1]))**.5
    if s<1: img=cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    h,w=img.shape[:2]
    t=time.time(); m,_=L.detect(img); dt=time.time()-t
    clean=m.mean()
    size=int(rng.choice([64,96,128])); angle=float(rng.choice([0,0,10,30,60,90,180])); scale=float(rng.choice([1.0,1.0,1.05])); q=int(rng.choice([95,85,75]))
    while True:
        y0,x0,y1,x1=rng.integers(20,h-size-20),rng.integers(20,w-size-20),rng.integers(20,h-size-20),rng.integers(20,w-size-20)
        if max(abs(y1-y0),abs(x1-x0))>size*1.5: break
    fake,gt,M=forge(img,y0,x0,y1,x1,size,angle,scale)
    _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,q]); fake=cv.imdecode(b,1)
    m2,(oy,ox,best,r,valid)=L.detect(fake)
    src=np.zeros_like(gt); src[y0:y0+size,x0:x0+size]=True
    hit=m2[gt].mean(); tex=valid[gt].mean()
    other=(m2&~gt&~cv.dilate(src.astype(np.uint8),np.ones((int(size*.6),)*2)).astype(bool)).mean()
    print(f"{i:3d} {f.split('/')[-1][:24]:24s} clean {clean*100:5.2f}% | s{size} a{angle:3.0f} x{scale} q{q} hit {hit:.2f} tex {tex:.2f} other {other*100:.2f}% {dt:.1f}s", flush=True)
