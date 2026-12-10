import numpy as np, cv2 as cv, glob, time
from gui.sherloq_app.core import hide_adaptive as A
rng=np.random.default_rng(0)
# tiny STC sanity
for trial in range(5):
    n=2000; m=200; x=rng.integers(0,2,n); rho=rng.random(n)+0.1; msg=rng.integers(0,2,m); cols=A._submatrix('k',n//m)
    y=A.stc_embed(x,rho,msg,cols); assert np.array_equal(A.stc_extract(y,m,cols),msg); print('changes',int((y!=x).sum()),'of',m)
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
im=cv.resize(cv.imread(sorted(glob.glob(S+'/cam/real/*.jpg'))[3]),(800,600),interpolation=cv.INTER_AREA)
for bpp in (0.05,0.2):
    L=int(bpp*min(im.size,A.MAX_ELEMENTS)/8); pay=bytes(rng.integers(0,256,L,dtype=np.uint8))
    t=time.time(); out,ch,rate=A.embed(im,pay,'pw',rng); te=time.time()-t
    t=time.time(); back=A.extract(out,'pw'); tx=time.time()-t
    print(bpp,L,'embed %.1fs extract %.2fs'%(te,tx),back==pay,'changes',ch,'rate %.3f'%rate,'max diff',np.abs(out.astype(int)-im).max(),'wrong pw',A.extract(out,'x')==pay)
