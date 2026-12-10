import cv2 as cv, numpy as np, glob, pickle, time, sys
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import roc_auc_score
from gui.sherloq_app.core import stego_ml as M, spectrum, cfa
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
G={'flux':'flux_dev_example.png','hidream':'hidream_hidream_full_example.png','sd35':'sd3_sd3.5_simple_example.png','sdxl':'sdxl_sdxl_simple_example.png','yosemite':'inpaint_yosemite_inpaint_example.png'}
GEN={k:cv.imread(S+'/gen/'+f) for k,f in G.items()}
T=128; STEP=64; R=320
def resave(im,q): return im if q is None else cv.imdecode(cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,q])[1],1)
def rand_tiles(im,n,rng):
    h,w=im.shape[:2]; out=[]
    for _ in range(n):
        y=rng.integers(0,h-T+1); x=rng.integers(0,w-T+1); out.append(np.ascontiguousarray(im[y:y+T,x:x+T]))
    return out
def v1024(im):
    h,w=im.shape[:2]; s=1024/min(h,w); return cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA) if s<1 else im
def sm(m): return m[4::8,4::8].astype(np.float16)
def grid(shape):
    h,w=shape[:2]; return [(y,x) for y in range(0,h-T+1,STEP) for x in range(0,w-T+1,STEP)]
def map_feats(im): return np.array([M.color_features(im[y:y+T,x:x+T]) for y,x in grid(im.shape)],np.float32)
def photo_job(args):
    i,f=args; rng=np.random.default_rng(i); im=cv.imread(f)
    if im is None or not M.is_color(im): return None
    small=v1024(im)
    train=processed_tiles(im,16,rng)+processed_tiles(small,8,rng)
    # composites for every generator (held-out evaluation) and a clean resave
    h,w=small.shape[:2]; y=int(rng.integers(0,h-R+1)); x=int(rng.integers(0,w-R+1))
    out={'photo':i,'train':np.array(train,np.float32),'box':(y,x),'eval':{}}
    for fmt,q in (('jpg90',90),('png',None)):
        clean=resave(small,q); out['eval'][('clean',fmt)]=(map_feats(clean),sm(spectrum.score_map(clean)),sm(cfa.score_map(clean)))
        for k,g in GEN.items():
            gy=int(rng.integers(0,g.shape[0]-R+1)); gx=int(rng.integers(0,g.shape[1]-R+1))
            comp=small.copy(); comp[y:y+R,x:x+R]=g[gy:gy+R,gx:gx+R]; comp=resave(comp,q)
            out['eval'][(k,fmt)]=(map_feats(comp),sm(spectrum.score_map(comp)),sm(cfa.score_map(comp)))
    out['shape']=small.shape[:2]
    return out
def processed_tiles(im,n,rng):
    out=[]
    for j in range(n):
        x=im
        if rng.random()<0.5:
            s=rng.uniform(0.4,0.9) if x.shape[0]<2000 else rng.uniform(0.15,0.5)
            y0=rng.integers(0,max(1,x.shape[0]-int(T/s)-2)); x0=rng.integers(0,max(1,x.shape[1]-int(T/s)-2))
            x=cv.resize(np.ascontiguousarray(x[y0:y0+int(T/s)+2,x0:x0+int(T/s)+2]),None,fx=s,fy=s,interpolation=cv.INTER_AREA)
        t=rand_tiles(x,1,rng)[0]
        q=None if rng.random()<1/3 else int(rng.integers(80,99))
        out.append(M.color_features(resave(t,q)))
    return out
def gen_train(k,rng):
    return np.array(processed_tiles(GEN[k],400,rng),np.float32)
if __name__=='__main__':
    t0=time.time()
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))
    with ProcessPoolExecutor(4) as ex: P=[p for p in ex.map(photo_job,enumerate(fs)) if p]
    rng=np.random.default_rng(0); GT={k:gen_train(k,rng) for k in GEN}
    pickle.dump((P,GT),open(S+'/ml/gen_loc.pkl','wb')); print('features',len(P),round(time.time()-t0),flush=True)
