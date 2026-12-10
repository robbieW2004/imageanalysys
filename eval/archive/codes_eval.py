import cv2 as cv, numpy as np, glob, time, sys
from gui.sherloq_app.core import hidden_codes as H
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
enc=cv.QRCodeEncoder.create()
def qr(text, module): return cv.resize(enc.encode(text),None,fx=module,fy=module,interpolation=cv.INTER_NEAREST)
files=sorted(glob.glob(S+'/cam/real/*.jpg'))
mode=sys.argv[1]
if mode=='pos':
    res={}; times=[]
    for i,f in enumerate(files[:40]):
        im=cv.imread(f)
        if im is None: continue
        im=cv.resize(im,(1600,1200),interpolation=cv.INTER_AREA)
        rng=np.random.default_rng(i)
        for case in ('lsb1','lsb2','lsb3','inv','bit2','alpha','visible'):
            st=im.copy(); txt=f'case {case} {i}'
            module={'lsb1':1,'lsb2':2}.get(case,3)
            q=qr(txt,module); h,w=q.shape; y,x=int(rng.integers(0,1200-h)),int(rng.integers(0,1600-w)); ch=int(rng.integers(0,3))
            if case in ('lsb1','lsb2','lsb3'): st[y:y+h,x:x+w,ch]=(st[y:y+h,x:x+w,ch]&0xFE)|(q>0)
            elif case=='inv': st[y:y+h,x:x+w,ch]=(st[y:y+h,x:x+w,ch]&0xFE)|(q==0)
            elif case=='bit2': st[y:y+h,x:x+w,ch]=(st[y:y+h,x:x+w,ch]&0xFB)|((q>0)<<2).astype(np.uint8)
            elif case=='alpha':
                a=np.full(im.shape[:2],255,np.uint8); a[y:y+h,x:x+w]-= (q==0).astype(np.uint8); st=np.dstack([st,a])
            elif case=='visible':
                q=qr(txt,4); h,w=q.shape; y,x=min(y,1200-h),min(x,1600-w); st[y:y+h,x:x+w]=q[:,:,None]
            t=time.time(); r=H.search(st); times.append(time.time()-t)
            ok=any(c.text==txt and (c.hidden or case=='visible') for c in r.codes)
            res[case]=res.get(case,0)+ok
    print(res, 'time mean %.2f max %.2f'%(np.mean(times),np.max(times)))
else:
    from PIL import Image
    allf=[f for f in glob.glob(S+'/**/*',recursive=True) if f.lower().endswith(('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.gif'))]
    allf=allf[int(sys.argv[2])::int(sys.argv[3])]
    n=0; hits=0; t0=time.time()
    for f in allf:
        im=cv.imread(f,cv.IMREAD_UNCHANGED)
        if im is None or im.ndim<2: continue
        if im.shape[0]*im.shape[1]>6e6: continue
        n+=1; r=H.search(im, H.palette_indices(f))
        if r.codes: hits+=1; print('CODE',f.replace(S,''),r.summary_lines())
    print('neg files',n,'with codes',hits,'time %.0f'%(time.time()-t0))
