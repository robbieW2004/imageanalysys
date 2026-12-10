import cv2 as cv, numpy as np, glob
import cm_lib2 as L
img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[0]); s=(1e6/(img.shape[0]*img.shape[1]))**.5
img = cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
size=120; y0,x0=200,300; y1,x1=500,700
for angle in (0,10,20,45):
    patch=img[y0:y0+size,x0:x0+size].copy()
    M=cv.getRotationMatrix2D((size/2,size/2),angle,1.0)
    patch=cv.warpAffine(patch,M,(size,size),borderMode=cv.BORDER_REFLECT)
    fake=img.copy(); fake[y1:y1+size,x1:x1+size]=patch
    _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,90]); fake=cv.imdecode(b,1)
    for iters in (6,12):
        m,(oy,ox,best,r,valid)=L.detect(fake,iters=iters)
        # gt: dest pixel (y,x) in patch coords p -> source = Minv p
        Mi=cv.invertAffineTransform(M)
        yy,xx=np.mgrid[y1+12:y1+size-12:2, x1+12:x1+size-12:2]
        py=yy-y1; px=xx-x1
        sx=Mi[0,0]*px+Mi[0,1]*py+Mi[0,2]+x0; sy=Mi[1,0]*px+Mi[1,1]*py+Mi[1,2]+y0
        goy=sy-yy; gox=sx-xx
        foy=oy[yy//2,xx//2]; fox=ox[yy//2,xx//2]
        err=np.hypot(foy-goy,fox-gox)
        print(angle, iters, "correct<2px", (err<2).mean().round(2), "resid med", np.median(r[yy//2,xx//2]).round(1), "hit", m[y1:y1+size,x1:x1+size].mean().round(2))
print("--- cost at gt vs found")
gray=None
for angle in (0,20,45):
    patch=img[y0:y0+size,x0:x0+size].copy()
    M=cv.getRotationMatrix2D((size/2,size/2),angle,1.0)
    patch=cv.warpAffine(patch,M,(size,size),borderMode=cv.BORDER_REFLECT)
    fake=img.copy(); fake[y1:y1+size,x1:x1+size]=patch
    _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,90]); fake=cv.imdecode(b,1)
    F=L.features(cv.cvtColor(fake,cv.COLOR_BGR2GRAY))
    m,(oy,ox,best,r,valid)=L.detect(fake,iters=12)
    Mi=cv.invertAffineTransform(M)
    yy,xx=np.mgrid[y1+12:y1+size-12:2, x1+12:x1+size-12:2]
    py=yy-y1; px=xx-x1
    sx=np.rint(Mi[0,0]*px+Mi[0,1]*py+Mi[0,2]+x0).astype(int); sy=np.rint(Mi[1,0]*px+Mi[1,1]*py+Mi[1,2]+y0).astype(int)
    cg=((F[yy,xx]-F[sy,sx])**2).sum(-1)
    print(angle, "gt cost med", np.median(cg).round(1), "found cost med", np.median(best[yy//2,xx//2]).round(1), "feature norm", np.median((F[yy,xx]**2).sum(-1)).round(0))
