import cv2 as cv, numpy as np, time, glob
import cm_lib as L
img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[1]); s=(1e6/(img.shape[0]*img.shape[1]))**.5
img = cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
t=time.time(); F=L.features(g); print("feat", time.time()-t, F.shape)
h,w,c=F.shape; Ff=F.reshape(-1,c)
idx=np.random.default_rng(0).integers(0,h*w,h*w)
t=time.time(); d=Ff[idx].reshape(h,w,c)-F; e=np.einsum("ijk,ijk->ij",d,d); print("eval", time.time()-t)
F16=F.astype(np.float16); t=time.time(); d=F16.reshape(-1,c)[idx].reshape(h,w,c)-F16; print("eval16", time.time()-t)
t=time.time(); x = np.take(Ff, idx, axis=0); print("take", time.time()-t)
