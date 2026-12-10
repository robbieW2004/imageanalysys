import numpy as np, pickle, sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
R=pickle.load(open(S+'/ml/rich_feat.pkl','rb'))
names=['h1','v1','h2','v2','kb','h3','kv']
def cols(kerns,kind):
    c=[]
    for i,k in enumerate(names):
        if k in kerns:
            base=686+i*250
            if 'c' in kind: c+=range(base,base+125)
            if 's' in kind: c+=range(base+125,base+250)
    return np.array(c)
sets={'spam':np.arange(686),'col4':cols(['h1','v1','h2','kb'],'c'),'col7':cols(names,'c'),'colsp7':cols(names,'cs'),'all':np.arange(686+1750)}
test=np.array([r['photo']%3==0 for r in R]); tr=~test; scale=np.array([r['scale'] for r in R])
clf=sys.argv[1] if len(sys.argv)>1 else 'lr'
for nm,sl in sets.items():
    line=[]
    for meth in ('lsbm','hill'):
        for rt in (0.1,0.2,0.4):
            X0=np.array([r['clean'][sl] for r in R]); X1=np.array([r[(meth,rt)][sl] for r in R])
            if clf=='lr':
                Xtr=np.vstack([X0[tr],X1[tr]]); ytr=np.r_[np.zeros(tr.sum()),np.ones(tr.sum())]
                sc=StandardScaler().fit(Xtr); m=LogisticRegression(C=0.1,max_iter=5000).fit(sc.transform(Xtr),ytr)
                s0=m.decision_function(sc.transform(X0[test])); s1=m.decision_function(sc.transform(X1[test]))
            else:
                e=M.Ensemble.fit(X0[tr],X1[tr],learners=51,rng=np.random.default_rng(1))
                s0=e.votes(X0[test]); s1=e.votes(X1[test])
            auc=roc_auc_score(np.r_[np.zeros(len(s0)),np.ones(len(s1))],np.r_[s0,s1]); thr=np.quantile(s0,0.95)
            line.append('%s%.1f %.3f/%.2f'%(meth[0],rt,auc,(s1>thr).mean()))
    print(nm.ljust(7),' '.join(line),flush=True)
