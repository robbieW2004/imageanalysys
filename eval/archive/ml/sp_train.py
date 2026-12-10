import pickle, numpy as np, sys, time
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
R=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else S+'/ml/sp_feat.pkl','rb'))
RATES=sorted({k[1] for k in R[0] if isinstance(k,tuple)})
test=np.array([r['photo']%3==0 for r in R]); tr=~test
X=lambda key,m: np.array([r[key] for r,t in zip(R,m) if t])
print('train tiles',tr.sum(),'test',test.sum(),'dims',len(R[0]['clean']))
for meth in ('lsbm','hill'):
    for mode in ('per rate','mixed'):
        t=time.time()
        if mode=='mixed':
            rng=np.random.default_rng(1); pick=rng.integers(0,len(RATES),tr.sum())
            st=np.array([r[(meth,RATES[p])] for r,p in zip([r for r,t in zip(R,tr) if t],pick)])
            ens={None:M.Ensemble.fit(X('clean',tr),st,rng=np.random.default_rng(0))}
        else:
            ens={rt:M.Ensemble.fit(X('clean',tr),X((meth,rt),tr),rng=np.random.default_rng(0)) for rt in RATES}
        out=[]
        for rt in RATES:
            e=ens.get(rt,ens.get(None))
            fp=(e.votes(X('clean',test))>0.5).mean(); tp=(e.votes(X((meth,rt),test))>0.5).mean()
            out.append(f'{rt}: det {tp:.2f} fp {fp:.2f}')
        print(meth,mode,' | '.join(out),f'{time.time()-t:.0f}s')
