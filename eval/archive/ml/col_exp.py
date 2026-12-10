import cv2 as cv, numpy as np, glob, sys, pickle, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,S:='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/ml')
from sp_exp import lsbm, hill_sim
from gui.sherloq_app.core import stego_ml as M
T=2
KERNELS={'h1':np.array([[0,0,0],[0,-1,1],[0,0,0]],np.float32),'v1':np.array([[0,0,0],[0,-1,0],[0,1,0]],np.float32),
 'h2':np.array([[0,0,0],[1,-2,1],[0,0,0]],np.float32),'kb':np.array([[-1,2,-1],[2,-4,2],[-1,2,-1]],np.float32)/4}
def color_feats(im):
    x=im.astype(np.float32); out=[]
    for name,k in KERNELS.items():
        r=[np.clip(np.round(cv.filter2D(x[:,:,c],-1,k,borderType=cv.BORDER_REFLECT)[2:-2,2:-2]),-T,T).astype(int)+T for c in range(3)]
        n=2*T+1; idx=(r[0]*n+r[1])*n+r[2]
        h=np.bincount(idx.ravel(),minlength=n**3).astype(float); out.append(h/h.sum())
        # spatial-colour: residual of G with right neighbour's R and B
    return np.concatenate(out)
def feats(im): return np.concatenate([M.spatial_features(im), color_feats(im)])
def one(args):
    i,f=args; im=cv.imread(f)
    if im is None: return []
    h,w=im.shape[:2]; s=1024/min(h,w); im=cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
    rng=np.random.default_rng(i); rows=[]
    for k in range(6):
        y=rng.integers(0,im.shape[0]-256); x=rng.integers(0,im.shape[1]-256); t=im[y:y+256,x:x+256]
        r={'photo':i,'clean':feats(t)}
        for rt in (0.2,0.4): r[('lsbm',rt)]=feats(lsbm(t,rt,rng)); r[('hill',rt)]=feats(hill_sim(t,rt,rng))
        rows.append(r)
    return rows
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/../cam/real/*.jpg')); t=time.time()
    with ProcessPoolExecutor(4) as ex: R=[r for rs in ex.map(one,enumerate(fs)) for r in rs]
    pickle.dump(R,open(S+'/col_feat.pkl','wb')); print('tiles',len(R),round(time.time()-t))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    test=np.array([r['photo']%3==0 for r in R]); tr=~test
    for part,sl in (('spam',slice(0,686)),('color',slice(686,None)),('both',slice(None))):
        for meth in ('lsbm','hill'):
            for rt in (0.2,0.4):
                X0=np.array([r['clean'][sl] for r in R]); X1=np.array([r[(meth,rt)][sl] for r in R])
                Xtr=np.vstack([X0[tr],X1[tr]]); ytr=np.r_[np.zeros(tr.sum()),np.ones(tr.sum())]
                sc=StandardScaler().fit(Xtr); lr=LogisticRegression(C=0.1,max_iter=5000).fit(sc.transform(Xtr),ytr)
                s0=lr.decision_function(sc.transform(X0[test])); s1=lr.decision_function(sc.transform(X1[test]))
                auc=roc_auc_score(np.r_[np.zeros(len(s0)),np.ones(len(s1))],np.r_[s0,s1])
                thr=np.quantile(s0,0.95); print(part,meth,rt,'AUC %.3f det@5%%fp %.2f'%(auc,(s1>thr).mean()))
