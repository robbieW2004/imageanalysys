import numpy as np, pickle, sys
from sklearn.metrics import roc_auc_score
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
P,GT=pickle.load(open(S+'/ml/gen_loc.pkl','rb'))
T=128; STEP=64; R=320; GENS=list(GT)
def grid(shape):
    h,w=shape; return [(y,x) for y in range(0,h-T+1,STEP) for x in range(0,w-T+1,STEP)]
def vote_pixels(v,shape):
    acc=np.zeros(shape); n=np.zeros(shape)
    for (y,x),s in zip(grid(shape),v): acc[y:y+T,x:x+T]+=s; n[y:y+T,x:x+T]+=1
    return np.where(n>0,acc/np.maximum(n,1),0)
def up(a,shape):
    b=np.kron(a.astype(np.float32),np.ones((8,8),np.float32)); out=np.zeros(shape,np.float32); out[:b.shape[0],:b.shape[1]]=b[:shape[0],:shape[1]]; return out
def inside(shape,box):
    y,x=box; return np.array([y<=gy and gy+T<=y+R and x<=gx and gx+T<=x+R for gy,gx in grid(shape)])
rows=[]
for f in range(3):
    tr=[p for p in P if p['photo']%3!=f]; te=[p for p in P if p['photo']%3==f]
    C=np.vstack([p['train'] for p in tr])
    for k in GENS:
        rng=np.random.default_rng(f)
        Gt=np.vstack([GT[g] for g in GENS if g!=k]); Gt=Gt[rng.integers(0,len(Gt),len(C))]
        e=M.Ensemble.fit(C,Gt,learners=101,d_sub=150,rng=rng)
        for p in te:
            m=np.zeros(p['shape'],bool); y,x=p['box']; m[y:y+R,x:x+R]=True; ins=inside(p['shape'],p['box'])
            for fmt in ('jpg90','png'):
                for kind in ('clean',k):
                    feats,sp,cf=p['eval'][(kind,fmt)]; sp=up(sp,p['shape']); cf=up(cf,p['shape'])
                    v=e.votes(feats); vp=vote_pixels(v,p['shape'])
                    rec={'v':v.astype(np.float32),'ins':ins,'shape':p['shape'],'gen':k,'fmt':fmt,'kind':'clean' if kind=='clean' else 'comp','photo':p['photo'],
                         'votes':v[ins].mean(),'spec':sp[m].mean(),'cfa':cf[m].mean(),
                         'img_votes':v.mean(),'con_votes':v[ins].mean()-np.median(v[~ins]),
                         'con_spec':sp[m].mean()-np.median(sp[~m]),'con_cfa':cf[m].mean()-np.median(cf[~m])}
                    if kind!='clean':
                        for nm,mp in (('votes',vp),('spec',sp),('cfa',cf)):
                            rec['auc_'+nm]=roc_auc_score(m.ravel()[::7],mp.ravel()[::7]) if mp[m].std()+mp[~m].std()>0 else 0.5
                    rows.append(rec)
    print('fold',f,flush=True)
pickle.dump(rows,open(S+'/ml/gen_loc_rows.pkl','wb'))
for fmt in ('jpg90','png'):
    for k in GENS:
        cl=[r for r in rows if r['fmt']==fmt and r['gen']==k and r['kind']=='clean']; co=[r for r in rows if r['fmt']==fmt and r['gen']==k and r['kind']=='comp']
        out=[]
        for nm in ('votes','con_votes','con_spec'):
            thr=np.quantile([r[nm] for r in cl],0.95); det=np.mean([r[nm]>thr for r in co])
            out.append('%s det %.2f auc %.2f'%(nm,det,np.median([r['auc_'+nm.replace('con_','')] for r in co])))
        print(fmt,k.ljust(9),' | '.join(out))
