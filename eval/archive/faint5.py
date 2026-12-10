import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hide as H, hidden_codes as HC
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
P=[(0.7,6),(1.5,12),(2.5,24)]
def flat(g,shape,amp=8):
    mu=cv.blur(g,shape[::-1]); mx=cv.dilate(g,np.ones((3,3)),iterations=1); mx=-cv.blur(-mx,(1,1))
    hi=cv.dilate(g,np.ones(shape,np.uint8)); lo=cv.erode(g,np.ones(shape,np.uint8))
    v=cv.blur(g**2,shape[::-1])-mu**2; v[(hi>255-8)|(lo<3)]=1e9; hh,ww=shape
    v=v[hh//2:g.shape[0]-(hh-hh//2)+1, ww//2:g.shape[1]-(ww-ww//2)+1]
    return np.unravel_index(int(np.argmin(v)),v.shape)
def one(f):
    d=HC._Detectors(); im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA); out={}
    for mod in (3,6,10):
        m=H.qr_mask('faint mark',mod); g=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32); y,x=flat(g,m.shape)
        for amp in (2,4,8):
            o=H.faint_overlay(im,~m,amp,int(y),int(x)); go=cv.cvtColor(o,cv.COLOR_BGR2GRAY).astype(np.float32)
            for k,(a,b) in enumerate(P):
                r=cv.GaussianBlur(go,(0,0),a)-cv.GaussianBlur(go,(0,0),b)
                hit=any(t=='faint mark' for v in (((r>0)*255).astype(np.uint8),((r<=0)*255).astype(np.uint8)) for _,t,_ in d.run(v,barcodes=False))
                out[(mod,amp,k)]=hit
    return out
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[::5][:20]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(one,fs))
    for key in R[0]: print(key, sum(r[key] for r in R), len(R))
