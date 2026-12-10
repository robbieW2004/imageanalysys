import numpy as np, time, cv2 as cv, glob
from scipy.spatial import cKDTree
import cm_lib2 as L
img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[0]); s=(1e6/(img.shape[0]*img.shape[1]))**.5
img = cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
F=L.features(cv.cvtColor(img,cv.COLOR_BGR2GRAY))
for st in (2,3,4):
    P=F[::st,::st].reshape(-1,12)
    t=time.time(); T=cKDTree(P); t1=time.time(); d,i=T.query(P[::2],k=12,workers=-1); print(st,P.shape,"build",round(t1-t,2),"query",round(time.time()-t1,2))
