import cv2 as cv, numpy as np, glob, sys
import cm_lib2 as L
def forge(img, y0,x0,y1,x1,size,angle,scale=1.0):
    # dest square centred at (y1+size/2, x1+size/2) is source around (y0+size/2,x0+size/2) rotated
    c0=(x0+size/2, y0+size/2); c1=(x1+size/2, y1+size/2)
    M=cv.getRotationMatrix2D(c0, angle, scale); M[0,2]+=c1[0]-c0[0]; M[1,2]+=c1[1]-c0[1]
    warped=cv.warpAffine(img,M,(img.shape[1],img.shape[0]),flags=cv.INTER_LINEAR)
    out=img.copy(); out[y1:y1+size,x1:x1+size]=warped[y1:y1+size,x1:x1+size]
    gt=np.zeros(img.shape[:2],bool); gt[y1:y1+size,x1:x1+size]=True
    return out,gt,M
if __name__=="__main__":
    img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[0]); s=(1e6/(img.shape[0]*img.shape[1]))**.5
    img = cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    size=120; y0,x0=200,300; y1,x1=500,700
    for angle in (0,20,45,90,180):
      for scale in (1.0,1.15):
        fake,gt,M=forge(img,y0,x0,y1,x1,size,angle,scale)
        _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,90]); fake=cv.imdecode(b,1)
        m,(oy,ox,best,r,valid)=L.detect(fake,iters=int(sys.argv[1]) if len(sys.argv)>1 else 8)
        Mi=cv.invertAffineTransform(M)
        yy,xx=np.mgrid[y1+12:y1+size-12:2, x1+12:x1+size-12:2]
        sx=Mi[0,0]*xx+Mi[0,1]*yy+Mi[0,2]; sy=Mi[1,0]*xx+Mi[1,1]*yy+Mi[1,2]
        err=np.hypot(oy[yy//2,xx//2]-(sy-yy),ox[yy//2,xx//2]-(sx-xx))
        print(angle, scale, "correct<2px", (err<2).mean().round(2), "hit", m[gt].mean().round(2), "other", (m&~gt).sum()/gt.sum())
