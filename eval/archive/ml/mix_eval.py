import numpy as np, pickle
from sklearn.metrics import roc_auc_score
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
R=pickle.load(open(S+'/ml/rich_feat.pkl','rb'))
names=['h1','v1','h2','v2','kb','h3','kv']; sl=np.concatenate([np.arange(686+i*250,686+i*250+125) for i in range(7)])
ph=np.array([r['photo'] for r in R])
X0=np.array([r['clean'][sl] for r in R])
for meth in ('lsbm','hill'):
  for dsub in (150,300,600):
    res={}
    for fold in range(3):
        test=ph%3==fold; tr=~test
        rng=np.random.default_rng(fold)
        # mixed payload training: each training tile paired with one random rate
        rates=rng.choice([0.1,0.2,0.4],tr.sum())
        X1tr=np.array([R[i][(meth,rt)][sl] for i,rt in zip(np.flatnonzero(tr),rates)])
        e=M.Ensemble.fit(X0[tr],X1tr,learners=101,d_sub=dsub,rng=rng)
        for mode in ('votes','score'):
            f=getattr(e,mode); s0=f(X0[test])
            for rt in (0.1,0.2,0.4):
                s1=f(np.array([R[i][(meth,rt)][sl] for i in np.flatnonzero(test)]))
                res.setdefault((mode,rt),[]).append((s0,s1))
    out=[]
    for (mode,rt),v in res.items():
        s0=np.concatenate([a for a,b in v]); s1=np.concatenate([b for a,b in v])
        auc=roc_auc_score(np.r_[np.zeros(len(s0)),np.ones(len(s1))],np.r_[s0,s1]); thr=np.quantile(s0,0.95)
        out.append('%s %.1f %.3f/%.2f'%(mode[0],rt,auc,(s1>thr).mean()))
    print(meth,dsub,' '.join(out),flush=True)
