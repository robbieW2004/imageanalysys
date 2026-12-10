import cv2 as cv, numpy as np, glob, time
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import hidden_codes as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    im=cv.imread(f)
    if im is None: return None
    out=[]
    for size in ((1600,1200),None):
        x=cv.resize(im,size,interpolation=cv.INTER_AREA) if size else im
        if x.shape[0]*x.shape[1]>13e6: continue
        t=time.time(); r=H.search(x); out.append((r.summary_lines() if r.codes else None, time.time()-t, x.shape[0]*x.shape[1]))
    return f.split('/')[-1], out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        R=[r for r in ex.map(one,sorted(glob.glob(S+'/cam/real/*.jpg'))) if r]
    for n,o in R:
        for s,t,px in o:
            if s: print('CODE',n,s)
    t2=[t for n,o in R for s,t,px in o if px<2.5e6]; tb=[t/px*1e6 for n,o in R for s,t,px in o if px>=2.5e6]
    print('files',len(R),'searches',sum(len(o) for n,o in R),'2MP mean %.1f s'%np.mean(t2),'full res %.2f s per MP'%np.mean(tb))
