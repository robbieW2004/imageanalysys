import cv2 as cv, numpy as np
from gui.sherloq_app.core import hidden_codes as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
im=cv.imread(S+'/cam/real/Olympus_C40Z.jpg'); print(im.shape)
d=H._Detectors()
for size in ((1600,1200),None):
    x=cv.resize(im,size,interpolation=cv.INTER_AREA) if size else im
    for t in d.run(x): print(size,t[0],t[1],t[2].astype(int).tolist())
cv.imwrite(S+'/oly_small.jpg',cv.resize(im,(800,600)))
