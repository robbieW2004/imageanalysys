import cv2 as cv, numpy as np, glob
import cm_lib2 as L
from cm_diag2 import forge
img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[0]); s=(1e6/(img.shape[0]*img.shape[1]))**.5
img = cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
size=120; y0,x0=200,300; y1,x1=500,700
for angle in (0,20,90):
    fake,gt,M=forge(img,y0,x0,y1,x1,size,angle)
    _,b=cv.imencode(".jpg",fake,[cv.IMWRITE_JPEG_QUALITY,90]); fake=cv.imdecode(b,1)
    g=cv.cvtColor(fake,cv.COLOR_BGR2GRAY); F=L.features(g); h,w,_=F.shape
    Mi=cv.invertAffineTransform(M); ranks=[]
    for (py,px) in [(530,730),(560,760),(590,790),(540,800),(600,720)]:
        sx=Mi[0,0]*px+Mi[0,1]*py+Mi[0,2]; sy=Mi[1,0]*px+Mi[1,1]*py+Mi[1,2]
        c=((F-F[py,px])**2).sum(-1)
        yy,xx=np.mgrid[0:h,0:w]; c[np.hypot(yy-py,xx-px)<40]=np.inf
        cg=c[int(round(sy))-1:int(round(sy))+2, int(round(sx))-1:int(round(sx))+2].min()
        far=np.hypot(yy-sy,xx-sx)>4
        ranks.append(int((c[far]<cg).sum()))
    print(angle, "pixels elsewhere better than gt:", ranks)
