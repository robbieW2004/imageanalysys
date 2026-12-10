import cv2 as cv, numpy as np, glob, sys, pickle, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/ml')
from sp_exp import lsbm, hill_sim
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
T=2; n=2*T+1
f32=lambda a: np.array(a,np.float32)
KERNELS={'h1':f32([[0,0,0],[0,-1,1],[0,0,0]]),'v1':f32([[0,0,0],[0,-1,0],[0,1,0]]),
 'h2':f32([[0,0,0],[1,-2,1],[0,0,0]]),'v2':f32([[0,1,0],[0,-2,0],[0,1,0]]),
 'kb':f32([[-1,2,-1],[2,-4,2],[-1,2,-1]])/4,
 'h3':f32([[0,0,0,0,0],[0,0,0,0,0],[0,1,-3,3,-1],[0,0,0,0,0],[0,0,0,0,0]])/3,
 'kv':f32([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]])/12}
def rich(im):
    x=im.astype(np.float32); out=[]
    for k in KERNELS.values():
        r=[np.clip(np.round(cv.filter2D(x[:,:,c],-1,k,borderType=cv.BORDER_REFLECT)[2:-2,2:-2]),-T,T).astype(np.int64)+T for c in range(3)]
        h=np.bincount(((r[0]*n+r[1])*n+r[2]).ravel(),minlength=n**3).astype(float); out.append(h/h.sum())
        sp=np.zeros(n**3)
        for c in range(3):
            q=r[c]; sp+=np.bincount(((q[:,:-2]*n+q[:,1:-1])*n+q[:,2:]).ravel(),minlength=n**3)
            sp+=np.bincount(((q[:-2]*n+q[1:-1])*n+q[2:]).ravel(),minlength=n**3)
        out.append(sp/sp.sum())
    return np.concatenate(out)
def feats(im): return np.concatenate([M.spatial_features(im), rich(im)])
def one(args):
    i,f=args; im0=cv.imread(f)
    if im0 is None: return []
    rng=np.random.default_rng(i); rows=[]
    h,w=im0.shape[:2]; s=1024/min(h,w)
    for scale,im in (('small',cv.resize(im0,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)),('native',im0)):
        for k in range(6):
            y=rng.integers(0,im.shape[0]-256); x=rng.integers(0,im.shape[1]-256); t=np.ascontiguousarray(im[y:y+256,x:x+256])
            r={'photo':i,'scale':scale,'clean':feats(t)}
            for rt in (0.1,0.2,0.4): r[('lsbm',rt)]=feats(lsbm(t,rt,rng)); r[('hill',rt)]=feats(hill_sim(t,rt,rng))
            rows.append(r)
    return rows
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg')); t=time.time()
    with ProcessPoolExecutor(4) as ex: R=[r for rs in ex.map(one,enumerate(fs)) for r in rs]
    pickle.dump(R,open(S+'/ml/rich_feat.pkl','wb')); print('tiles',len(R),round(time.time()-t),flush=True)
