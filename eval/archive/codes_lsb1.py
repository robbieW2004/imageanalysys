import cv2 as cv, numpy as np, glob, time
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import hidden_codes as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(a):
    i,f=a; enc=cv.QRCodeEncoder.create()
    im=cv.imread(f)
    if im is None: return None
    im=cv.resize(im,(1600,1200),interpolation=cv.INTER_AREA); rng=np.random.default_rng(i)
    txt=f'tiny {i} '+'x'*int(rng.integers(0,60)); q=enc.encode(txt)>0; h,w=q.shape
    y,x=int(rng.integers(0,1200-h)),int(rng.integers(0,1600-w)); ch=int(rng.integers(0,3)); b=int(rng.integers(0,2))
    st=im.copy(); st[y:y+h,x:x+w,ch]=(st[y:y+h,x:x+w,ch]&~np.uint8(1<<b))|(q.astype(np.uint8)<<b)
    t=time.time(); r=H.search(st); dt=time.time()-t
    t=time.time(); r0=H.search(im); dt0=time.time()-t
    return any(c.text==txt for c in r.hidden), dt, len(r0.codes), dt0
if __name__=='__main__':
    files=sorted(glob.glob(S+'/cam/real/*.jpg'))[:40]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,enumerate(files)) if r]
    print('found',sum(r[0] for r in R),'of',len(R),'clean codes',sum(r[2] for r in R),'time stego %.2f clean %.2f'%(np.mean([r[1] for r in R]),np.mean([r[3] for r in R])))
