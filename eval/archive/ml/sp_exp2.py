import cv2 as cv, numpy as np, glob, sys, time, pickle
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/ml')
from sp_exp import lsbm, hill_sim
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
RATES=(0.1,0.2,0.4); T=256
def scaled(im,short):
    h,w=im.shape[:2]; s=short/min(h,w); return cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
def feats(im,rng):
    r={'clean':M.spatial_features(im)}
    for rt in RATES:
        r[('lsbm',rt)]=M.spatial_features(lsbm(im,rt,rng)); r[('hill',rt)]=M.spatial_features(hill_sim(im,rt,rng))
    return r
def one(args):
    i,f=args; im=cv.imread(f)
    if im is None: return [],None
    rng=np.random.default_rng(i); rows=[]
    for short in (1024,768):
        x=scaled(im,short)
        for y0 in range(0,x.shape[0]-T+1,T):
            for x0 in range(0,x.shape[1]-T+1,T):
                r=feats(x[y0:y0+T,x0:x0+T],rng); r['photo']=i; rows.append(r)
    full=None
    if i%3==0:
        full=feats(scaled(im,1024),rng); full['photo']=i
    return rows,full
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg')); t=time.time()
    with ProcessPoolExecutor(3) as ex: out=list(ex.map(one,enumerate(fs)))
    R=[r for rs,_ in out for r in rs]; F=[f for _,f in out if f]
    print('tiles',len(R),'full',len(F),'time',round(time.time()-t))
    pickle.dump((R,F),open(S+'/ml/sp_feat2.pkl','wb'))
