import cv2 as cv, numpy as np, glob, time
from gui.sherloq_app.core import hide as H
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA); out={}
    if im.max()<20: return None
    for amp in (2,3,4,6):
        t=time.time(); o,_,dec=H.faint_qr(im,'faint mark',3,amp); dt=time.time()-t
        out[amp]=(dec, dec and H.verify_codes(o,'faint mark')[0], dt)
    return out
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[::3][:31]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    for k in R[0]: print(k,'placed',sum(r[k][0] for r in R),'verified',sum(bool(r[k][1]) for r in R),len(R),'time %.1f max %.1f'%(np.mean([r[k][2] for r in R]),max(r[k][2] for r in R)))
