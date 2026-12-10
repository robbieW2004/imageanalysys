import cv2 as cv, numpy as np, time, glob
from gui.sherloq_app.core import embedded as EM
from gui.sherloq_app.core.utility import exiftool_exe
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
for n in ('Nikon_D3300.jpg','Samsung_NX1.jpg','Apple_iPhone_6.jpg'):
    f=S+'/cam/real/'+n
    t=time.time(); main=cv.imread(f); items=EM.analyse(f,main,exiftool_exe())
    print(n, round(time.time()-t,1),'s')
    for it in items: print('  ',it.source,'|',it.label,'|',it.comparison and (it.comparison.verdict, round(it.comparison.similarity,3), it.comparison.detail[:100]))
main=cv.imread(S+'/cam/real/Nikon_D3300.jpg'); prev=cv.resize(main,(640,425),interpolation=cv.INTER_AREA)
ed=main.copy(); cv.rectangle(ed,(1500,1000),(2300,1700),(40,120,40),-1)
t=time.time(); c=EM.compare(ed,prev); print('painted', c.verdict, round(c.similarity,3), c.detail, round(time.time()-t,2))
crop=main[400:2400, 600:3600]; c=EM.compare(crop,prev); print('crop', c.verdict, round(c.similarity,3), c.box, c.detail)
c=EM.compare(np.rot90(main).copy(),prev); print('rot', c.verdict, round(c.similarity,3), c.detail)
other=cv.imread(S+'/cam/real/Samsung_NX1.jpg'); c=EM.compare(other,prev); print('other', c.verdict, round(c.similarity,3))
c=EM.compare(main,cv.imdecode(cv.imencode('.jpg',prev,[cv.IMWRITE_JPEG_QUALITY,70])[1],1)); print('clean', c.verdict, round(c.similarity,3), c.changed)
