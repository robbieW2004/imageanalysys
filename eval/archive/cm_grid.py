import cv2 as cv, numpy as np, glob, itertools
import cm_lib2 as L
from cm_diag2 import forge
img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[0]); s=(1e6/(img.shape[0]*img.shape[1]))**.5
img = cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
size=120; y0,x0=200,300; y1,x1=500,700
cases=[]
for angle in (20,90):
    fake,gt,M=forge(img,y0,x0,y1,x1,size,angle)
    _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,90]); cases.append((angle,cv.imdecode(b,1),gt,M))
for hd,bk in [(4,1.0),(5,0.75),(5,1.0),(6,1.0),(6,0.75)]:
    L.HASH_DIMS=hd; L.BUCKET=bk; out=[]
    for angle,fake,gt,M in cases:
        m,(oy,ox,best,r,valid)=L.detect(fake,iters=6)
        Mi=cv.invertAffineTransform(M)
        yy,xx=np.mgrid[y1+12:y1+size-12:2, x1+12:x1+size-12:2]
        sx=Mi[0,0]*xx+Mi[0,1]*yy+Mi[0,2]; sy=Mi[1,0]*xx+Mi[1,1]*yy+Mi[1,2]
        err=np.hypot(oy[yy//2,xx//2]-(sy-yy),ox[yy//2,xx//2]-(sx-xx))
        out.append(f"{angle}:{(err<2).mean():.2f}/{m[gt].mean():.2f}")
    print(hd,bk,*out)
