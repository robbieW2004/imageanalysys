import cv2 as cv, numpy as np, itertools
from gui.sherloq_app.core import hide as H
def page(rng,dpi):
    s=int(2.5*dpi); img=np.full((s,s,3),rng.integers(225,250),np.float32)
    img+=rng.normal(0,rng.uniform(1.5,4),img.shape)
    img[...,0]-=rng.uniform(0,8)  # warm paper tint
    img=np.clip(img,0,255).astype(np.uint8)
    for y in range(int(0.2*dpi),s-int(0.2*dpi),int(0.25*dpi)):
        for x in range(int(0.2*dpi),s-int(0.4*dpi),int(0.12*dpi)):
            if rng.random()<0.8: cv.putText(img,chr(rng.integers(65,90)),(x,y),cv.FONT_HERSHEY_SIMPLEX,dpi/300*0.9,(30,30,30),max(1,dpi//300),cv.LINE_AA)
    return img
def jpg(img,q,sub):
    p=[cv.IMWRITE_JPEG_QUALITY,q,cv.IMWRITE_JPEG_SAMPLING_FACTOR,sub]
    return cv.imdecode(cv.imencode('.jpg',img,p)[1],1)
rng=np.random.default_rng(3); res={}
for i in range(12):
    for dpi in (300,600):
        pg=page(rng,dpi); mi,hr,dd,mo,yy=int(rng.integers(60)),int(rng.integers(24)),int(rng.integers(1,29)),int(rng.integers(1,13)),int(rng.integers(2000,2026))
        ser=str(rng.integers(100000,999999)); g=H.docucolor_grid(mi,hr,dd,mo,yy,ser); exp=(mi,hr,dd,mo,yy,ser)
        if i==0 and dpi==300: print('clean',H.verify_dots(pg,dpi,exp)[0])
        for st in (10,20,30,40):
            out=H.tracking_dots(pg,g,dpi,strength=st)
            for name,f in (('png',lambda x:x),('q95 444',lambda x:jpg(x,95,cv.IMWRITE_JPEG_SAMPLING_FACTOR_444)),('q90 420',lambda x:jpg(x,90,cv.IMWRITE_JPEG_SAMPLING_FACTOR_420))):
                k=(dpi,st,name); res[k]=res.get(k,0)+H.verify_dots(f(out),dpi,exp)[0]
for k,v in sorted(res.items()): print(k,v,'of 12')
