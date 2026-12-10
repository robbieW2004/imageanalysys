import pickle, numpy as np, time
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
R,F=pickle.load(open(S+'/ml/sp_feat2.pkl','rb'))
RATES=(0.1,0.2,0.4)
test=np.array([r['photo']%3==0 for r in R]); tr=~test
X=lambda rows,key: np.array([r[key] for r in rows])
TR=[r for r,t in zip(R,tr) if t]; TE=[r for r,t in zip(R,test) if t]
print('train',len(TR),'test tiles',len(TE),'full',len(F))
for meth in ('lsbm','hill'):
    rng=np.random.default_rng(1); pick=rng.integers(0,3,len(TR))
    st=np.array([r[(meth,RATES[p])] for r,p in zip(TR,pick)])
    for d in (100,200,400):
        t=time.time(); e=M.Ensemble.fit(X(TR,'clean'),st,learners=101,d_sub=d,rng=np.random.default_rng(0))
        v0t=e.votes(X(TE,'clean')); v0f=e.votes(X(F,'clean'))
        out=[]
        for rt in RATES:
            out.append(f"{rt}: tile {(e.votes(X(TE,(meth,rt)))>0.5).mean():.2f} full {(e.votes(X(F,(meth,rt)))>0.5).mean():.2f}")
        print(meth,'d',d,'fp tile %.2f full %.2f |'%((v0t>0.5).mean(),(v0f>0.5).mean()),' | '.join(out),f'{time.time()-t:.0f}s')
