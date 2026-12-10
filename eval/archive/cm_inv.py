import cv2 as cv, numpy as np, glob
import cm_lib2 as L
img = cv.imread(sorted(glob.glob("cam/real/*.jpg"))[0],0)[:400,:400]
F=L.features(img); Fr=L.features(np.ascontiguousarray(np.rot90(img)))
Fb=np.rot90(Fr,-1)
d=((F-Fb)**2).sum(-1)[20:-20,20:-20]
print("90deg cost med", np.median(d), "per feature rel", (np.abs(F-Fb)[20:-20,20:-20].mean((0,1))/np.abs(F).mean((0,1))).round(3))
# neighbour cost (1px shift)
d1=((F[:,1:]-F[:,:-1])**2).sum(-1); print("1px shift cost med", np.median(d1))
