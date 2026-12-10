import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hide as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
for f in sorted(glob.glob(S+'/cam/real/*.jpg'))[::5][:20]:
    im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA)
    m=H.qr_mask('faint mark',2); w=H.flat_windows(im,m.shape,12,2)
    if not w:
        g=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32); k=np.ones(m.shape,np.uint8)
        print(f.split('/')[-1], m.shape, (cv.dilate(g,k)>251).mean(), (cv.erode(g,k)<2).mean(), g.min(), g.max())
