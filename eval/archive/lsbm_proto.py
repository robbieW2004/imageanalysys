import glob, numpy as np, cv2 as cv, sys
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def lsbm(x, rate, rng):
    x=x.astype(np.int16).copy(); m=rng.random(x.shape)<rate
    bits=rng.integers(0,2,x.shape); need=m&((x&1)!=bits)
    s=rng.choice([-1,1],x.shape); s[x==0]=1; s[x==255]=-1
    x[need]+=s[need]; return x.astype(np.uint8)
def hcf_com(h):
    H=np.abs(np.fft.fft(h))[1:len(h)//2+1]; k=np.arange(1,len(H)+1); return (k*H).sum()/H.sum()
def adj_com(x):
    a=x[:,:-1].ravel().astype(np.int64); b=x[:,1:].ravel().astype(np.int64)
    h=np.bincount(a*256+b, minlength=65536).reshape(256,256).astype(float)
    H=np.abs(np.fft.fft2(h))[:128,:128]; i,j=np.mgrid[1:129,1:129]; H=H.copy(); H[0,0]=0
    return ((i+j)*H).sum()/H.sum()
def down(x):
    h,w=x.shape[0]//2*2,x.shape[1]//2*2; x=x[:h,:w].astype(np.int32)
    return x[0::2,0::2]+x[1::2,0::2]+x[0::2,1::2]+x[1::2,1::2]
def ale(x):
    h=np.bincount(x.ravel(),minlength=256).astype(float)
    n=np.arange(1,255); ext=((h[n]-h[n-1])*(h[n]-h[n+1]))>0
    return np.abs(2*h[n]-h[n-1]-h[n+1])[ext].sum()/x.size
def ale2(x):
    a=x[:,:-1].astype(int); b=x[:,1:].astype(int); d=a==b
    v=a[d]; h=np.bincount(v,minlength=256).astype(float)
    n=np.arange(1,255); ext=((h[n]-h[n-1])*(h[n]-h[n+1]))>0
    return np.abs(2*h[n]-h[n-1]-h[n+1])[ext].sum()/x.size
def feats(x):
    xd=down(x)
    f1=hcf_com(np.bincount(x.ravel(),minlength=256).astype(float))/hcf_com(np.bincount(xd.ravel(),minlength=1024).astype(float))
    f2=adj_com(x)
    f3=ale(x); f4=ale2(x)
    return [f1,f2,f3,f4]
def one(f):
    im=cv.imread(f,0)
    if im is None: return None
    im=cv.resize(im,(512,int(512*im.shape[0]/im.shape[1])),interpolation=cv.INTER_AREA)
    rng=np.random.default_rng(abs(hash(f))%2**32)
    return [feats(im)]+[feats(lsbm(im,r,rng)) for r in (0.25,0.5,1.0)]
if __name__=='__main__':
    files=sorted(glob.glob(S+'/cam/real/*.jpg'))
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,files) if r]
    R=np.array(R)  # n,4 rates, 4 feats
    from sklearn.metrics import roc_auc_score
    names=['hcf_ratio','adj_com','ale','ale2']
    for j,nm in enumerate(names):
        for k,r in enumerate((0.25,0.5,1.0)):
            y=np.r_[np.zeros(len(R)),np.ones(len(R))]; s=np.r_[R[:,0,j],R[:,k+1,j]]
            a=roc_auc_score(y,s); print(nm,r,'AUC %.3f'%max(a,1-a), 'dir', '+' if a>=0.5 else '-')
