import cv2 as cv, numpy as np, glob, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import stego_ml as M, hide_adaptive as A
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
RATES=(0.1,0.2,0.4)
def tiles(f):
    im=cv.imread(f)
    if im is None: return []
    h,w=im.shape[:2]; s=1024/min(h,w)
    im=cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
    out=[]
    for y in range(0,im.shape[0]-511,512):
        for x in range(0,im.shape[1]-511,512): out.append(im[y:y+512,x:x+512])
    return out
def lsbm(im,rate,rng):
    x=im.astype(np.int16); ch=rng.random(x.shape)<rate/2
    s=rng.choice((-1,1),x.shape); s[x==0]=1; s[x==255]=-1
    return np.clip(x+ch*s,0,255).astype(np.uint8)
def tern_h(p): 
    q=1-2*p; return -2*p*np.log2(np.maximum(p,1e-300))-q*np.log2(np.maximum(q,1e-300))
def hill_sim(im,rate,rng):
    rho=np.dstack([A.hill_costs(im[:,:,k]) for k in range(3)]); n=rho.size; target=rate*n
    lo,hi=1e-6,1e6
    for _ in range(60):
        lam=np.sqrt(lo*hi); e=np.exp(-lam*rho); p=e/(1+2*e)
        if tern_h(p).sum()>target: lo=lam
        else: hi=lam
    r=rng.random(rho.shape); x=im.astype(np.int16)
    x=x+(r<p)-((r>=p)&(r<2*p))
    return np.clip(x,0,255).astype(np.uint8)
def one(args):
    i,f=args; rng=np.random.default_rng(i); rows=[]
    for t,im in enumerate(tiles(f)):
        r={'photo':i,'clean':M.spatial_features(im)}
        for rt in RATES:
            r[('lsbm',rt)]=M.spatial_features(lsbm(im,rt,rng))
            r[('hill',rt)]=M.spatial_features(hill_sim(im,rt,rng))
        rows.append(r)
    return rows
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg')); t=time.time()
    with ProcessPoolExecutor(4) as ex: R=[r for rs in ex.map(one,enumerate(fs)) for r in rs]
    print('tiles',len(R),'time',round(time.time()-t))
    import pickle; pickle.dump(R,open(S+'/ml/sp_feat.pkl','wb'))
