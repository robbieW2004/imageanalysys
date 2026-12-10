import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hide as H
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA); out={}
    if im.max()<20: return None
    for mod in (3,):
        for amp in (2,3,4,6):
            import time; t=time.time(); o,_,dec=H.faint_qr(im,'faint mark',mod,amp,tries=40); out[('t',amp)]=(time.time()-t,0)
            out[(mod,amp)]=(dec, dec and H.verify_codes(o,'faint mark')[0])
    return out
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[::5][:20]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    for key in R[0]: print(key, 'placed',round(sum(r[key][0] for r in R),1),'full search',sum(r[key][1] for r in R), len(R))
