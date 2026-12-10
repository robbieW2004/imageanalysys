import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hidden_codes as Hc, hide as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def bars(img,pts):
    g=img if img.ndim==2 else cv.cvtColor(img[:,:,:3],cv.COLOR_BGR2GRAY)
    p=pts.astype(np.float32)
    best=0
    for k in range(2):
        q=np.roll(p,k,0)
        a=np.linalg.norm(q[1]-q[0]); b=np.linalg.norm(q[2]-q[1])
        W,Hh=int(max(a,8)),int(max(b,8))
        M=cv.getPerspectiveTransform(q,np.float32([[0,0],[W,0],[W,Hh],[0,Hh]]))
        r=cv.warpPerspective(g,M,(W,Hh),flags=cv.INTER_LINEAR).astype(np.float32)
        rows=r[int(Hh*0.15):int(Hh*0.85)]
        if len(rows)<3 or rows.std()<1: continue
        idx=np.linspace(0,len(rows)-1,6).astype(int); R=rows[idx]; R=R-R.mean(1,keepdims=True)
        n=np.linalg.norm(R,axis=1)+1e-6; C=(R@R.T)/np.outer(n,n)
        best=max(best,float(C[np.triu_indices(len(R),1)].mean()))
    return best
d=Hc._Detectors(); im=cv.imread(S+'/cam/real/Olympus_C40Z.jpg')
for x in (cv.resize(im,(1600,1200),interpolation=cv.INTER_AREA),im):
    for k,t,p in d.run(x): print('false',t,round(bars(x,p),3))
for i,f in enumerate(sorted(glob.glob(S+'/cam/real/*.jpg'))[:8]):
    c=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA)
    for mod,hgt in ((3,100),(4,140),(6,200)):
        m,dig=H.ean13_mask('590123412345',mod,hgt)
        o=H.hide_mask_in_plane(c,m,'Red',0,100+i*20,100+i*30,False); v=((o[:,:,2]&1)*255).astype(np.uint8)
        for k,t,p in d.run(v): print('true',mod,round(bars(v,p),3))
        pl=c.copy(); pl[100:100+m.shape[0],200:200+m.shape[1]]=np.where(m[...,None],20,235)
        for k,t,p in d.run(pl): print('plain',mod,round(bars(pl,p),3))
        rot=cv.warpAffine(pl,cv.getRotationMatrix2D((600,450),17,1),(1200,900),borderValue=(128,128,128))
        for k,t,p in d.run(rot): print('rot',mod,round(bars(rot,p),3))
