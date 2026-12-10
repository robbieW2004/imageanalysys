"""Held out evaluation with Sherloq's real hiders: password LSB matching on
full images, Adaptive Hiding (STC) on 512 px crops; plus clean 512 crops and
generator images for false alarms."""
import cv2 as cv, numpy as np, pickle, glob, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.bench import train_stego as T
from gui.sherloq_app.core import stego_ml as M, hide, hide_adaptive as A
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
FOLDS=3
def job(args):
    f,path,i=args
    models={k:M.Ensemble.load(f'{S}/ml/fold{f}_{k}.npz') for k in ('lsbm','hill')}
    rng=np.random.default_rng(i); out=[]
    for version,img in T.image_versions(path):
        n=img[:,:,:3].size
        def run(im): 
            v,g=M.analyse(im,{'LSB matching':models['lsbm'],'Adaptive (HILL)':models['hill']}); return {x.name:(x.score,x.threshold,x.flagged) for x in v},len(g)
        r,ng=run(img); out.append((version,'clean',0,r,ng))
        for rate in (0.05,0.1,0.2):
            pay=rng.bytes(int(rate*n/8)-7)
            out.append((version,'keyed',rate,run(hide.keyed_write(img,pay,'pw',True,rng))[0],ng))
        if version=='1024':
            h,w=img.shape[:2]; crop=np.ascontiguousarray(img[h//2-256:h//2+256,w//2-256:w//2+256])
            r,ng=run(crop); out.append(('crop512','clean',0,r,ng))
            for rate in (0.1,0.2,0.35):
                pay=rng.bytes(int(rate*crop.size/8))
                st,changed,bpe=A.embed(crop,pay,'pw',rng)
                out.append(('crop512','stc',rate,run(st)[0],ng))
                out.append(('crop512','keyed',rate,run(hide.keyed_write(crop,pay[:int(rate*crop.size/8)-7],'pw',True,rng))[0],ng))
    return i,out
if __name__=='__main__':
    rows=pickle.load(open(S+'/ml/train_rows.pkl','rb'))
    paths=sorted({r['path'] for r in rows}); idx={r['path']:r['photo'] for r in rows}
    t=time.time()
    for f in range(FOLDS):
        train=[r for r in rows if r['photo']%FOLDS!=f]
        for k in ('lsbm','hill'):
            m=T.fit(train,k,seed=f); cvr=T.cross_validate(train,k)  # thresholds from the training folds only
            m.meta=T.summary(cvr); m.save(f'{S}/ml/fold{f}_{k}.npz')
        print('fold',f,'trained',round(time.time()-t),flush=True)
    jobs=[(idx[p]%FOLDS,p,idx[p]) for p in paths]
    with ProcessPoolExecutor(4) as ex: res=list(ex.map(job,jobs))
    pickle.dump(res,open(S+'/ml/real_eval.pkl','wb')); print('done',round(time.time()-t))
