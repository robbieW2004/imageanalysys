import cv2 as cv, glob, time
from gui.sherloq_app.core import hidden_codes as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
ts=[]
for f in sorted(glob.glob(S+'/cam/real/*.jpg'))[::12][:8]:
    x=cv.resize(cv.imread(f),(1600,1200),interpolation=cv.INTER_AREA); t=time.time(); H.search(x); ts.append(time.time()-t)
print(['%.1f'%t for t in ts], sum(ts)/len(ts))
