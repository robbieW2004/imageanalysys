import cv2 as cv, numpy as np, glob, os, json
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import stego_jpeg as SJ, jpeg_codec as J, hide_jpeg as HJ
from gui.sherloq_app.core.jpeg import file_tables
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def betas(path):
    t=file_tables(path)[0]; y=SJ.file_luma(path); ex=SJ.file_coefficients(path)
    if y is None: y=SJ.luminance(cv.imread(path))
    cp,_=SJ.coefficients(y,t); cal,_=SJ.coefficients(y[4:,4:],t)
    g=ex[0]; r,c=min(g.shape[0],y.shape[0]//8),min(g.shape[1],y.shape[1]//8)
    ce=g[:r,:c].reshape(-1,8,8).astype(np.int32)
    bp=SJ.f5_beta(cp,cal)[0]; be=SJ.f5_beta(ce,cal)[0]
    bs=[]
    for mode in SJ.MODES:
        H=SJ._mode_hist(ce,mode); Hp=SJ._mode_hist(cp,mode)*(len(ce)/len(cp))
        h=SJ._mode_hist(cal,mode)*(len(ce)/len(cal))*np.where(Hp>0,H/np.maximum(Hp,1),1)
        den=h[1]**2+(h[2]-h[1])**2
        if den>0: bs.append((h[1]*(H[0]-h[0])+(H[1]-h[1])*(h[2]-h[1]))/den)
    return bp,be,float(np.mean(bs))
def one(f):
    try:
        data=open(f,'rb').read(); j0=J.read(data)
    except Exception: return None
    out={'clean':betas(f)}
    if os.path.basename(f) in SUB:
        rng=np.random.default_rng(len(data)); cap=HJ.capacity(j0,'F5')
        for sh in (0.05,0.1,0.25):
            j=J.read(data); HJ.embed(j,'F5',bytes(rng.integers(0,256,int(cap*sh),dtype=np.uint8)),'pw')
            p=os.path.join(S,f'f5v_{os.getpid()}.jpg'); open(p,'wb').write(J.write(j))
            try: out[sh]=betas(p)
            finally: os.remove(p)
    return os.path.basename(f),out
SUB=set(json.loads(l)[0] for l in open(S+'/hj_eval.jsonl'))
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    json.dump(R,open(S+'/f5var.json','w'))
    for k in ('clean',0.05,0.1,0.25):
        v=np.array([o[k] for _,o in R if k in o]);
        print(k,len(v),'flag px/ex/corr',(v>=SJ.BETA_FLAG).sum(0),'p95',np.percentile(v,95,axis=0).round(3),'median',np.median(v,0).round(3))
