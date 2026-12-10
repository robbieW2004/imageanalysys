import cv2 as cv, numpy as np, pickle
from sklearn.metrics import roc_auc_score
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
rows=pickle.load(open(S+'/ml/train_rows.pkl','rb'))
G={'flux':'flux_dev_example.png','hidream':'hidream_hidream_full_example.png','sd35':'sd3_sd3.5_simple_example.png','sdxl':'sdxl_sdxl_simple_example.png','yosemite':'inpaint_yosemite_inpaint_example.png'}
rng=np.random.default_rng(0)
def jpg(t,q): return cv.imdecode(cv.imencode('.jpg',t,[cv.IMWRITE_JPEG_QUALITY,q])[1],1)
gen={}
for k,f in G.items():
    im=cv.imread(S+'/gen/'+f); grid=M.tile_grid(im.shape,128,256)
    gen[k]=np.array([M.color_features(jpg(np.ascontiguousarray(im[y:y+s,x:x+s]),int(rng.integers(90,99)))) for y,x,s in grid])
    print(k,len(grid),flush=True)
ph=np.array([r['photo'] for r in rows])
for held in G:
    test_cam=[r for r in rows if r['photo']%3==0]; tr_cam=[r for r in rows if r['photo']%3!=0]
    C=np.vstack([r['clean'][rng.choice(len(r['clean']),min(8,len(r['clean'])),replace=False)] for r in tr_cam])
    Gt=np.vstack([v for k,v in gen.items() if k!=held])
    # balance by pairing: resample generator tiles to camera count
    Gt=Gt[rng.integers(0,len(Gt),len(C))]
    e=M.Ensemble.fit(C,Gt,learners=51,d_sub=150,rng=rng)
    s0=np.concatenate([e.votes(r['clean']) for r in test_cam]); s1=e.votes(gen[held])
    thr=np.quantile(s0,0.95)
    print(held,'AUC %.3f det@5%% %.2f'%(roc_auc_score(np.r_[np.zeros(len(s0)),np.ones(len(s1))],np.r_[s0,s1]),(s1>thr).mean()),flush=True)
