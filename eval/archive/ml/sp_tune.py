import pickle, numpy as np
from gui.sherloq_app.core import stego_ml as M
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
R=pickle.load(open(S+'/ml/sp_feat.pkl','rb'))
test=np.array([r['photo']%3==0 for r in R]); tr=~test
X=lambda key,m: np.array([r[key] for r,t in zip(R,m) if t])
for meth in ('lsbm','hill'):
    rt=0.4; c0,c1,t0,t1=X('clean',tr),X((meth,rt),tr),X('clean',test),X((meth,rt),test)
    sc=StandardScaler().fit(np.vstack([c0,c1]))
    lr=LogisticRegression(C=1.0,max_iter=3000).fit(sc.transform(np.vstack([c0,c1])),np.r_[np.zeros(len(c0)),np.ones(len(c1))])
    p0,p1=lr.predict(sc.transform(t0)),lr.predict(sc.transform(t1)); print(meth,'logreg det %.2f fp %.2f'%(p1.mean(),p0.mean()))
    for d in (10,30,60,100):
        e=M.Ensemble.fit(c0,c1,learners=101,d_sub=d,rng=np.random.default_rng(0))
        print(meth,'ens d_sub',d,'det %.2f fp %.2f'%((e.votes(t1)>0.5).mean(),(e.votes(t0)>0.5).mean()))
    # paired difference sanity: how far stego moves features vs cover spread
    dlt=(c1-c0).mean(0); sd=c0.std(0)+1e-9; print(meth,'max |shift|/sd', np.round(np.sort(np.abs(dlt/sd))[-5:],3))
