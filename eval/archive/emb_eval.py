import cv2 as cv, numpy as np, glob, os, json
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import embedded as EM
from gui.sherloq_app.core.utility import exiftool_exe
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    try:
        main=cv.imread(f); its=[i for i in EM.find(f,exiftool_exe()) if i.image is not None]
        if not its: return os.path.basename(f), None
        best=max(its,key=lambda i:i.image.shape[0]*i.image.shape[1]); small=min(its,key=lambda i:i.image.shape[0]*i.image.shape[1])
        r={'n':len(its),'sizes':[i.image.shape[:2] for i in its]}
        r['clean']=[EM.compare(main,i.image).verdict for i in its]
        h,w=main.shape[:2]; rng=np.random.default_rng(len(f))
        # object removal: inpaint a 6% area ellipse
        m=np.zeros((h,w),np.uint8); cy,cx=int(h*rng.uniform(.3,.7)),int(w*rng.uniform(.3,.7))
        cv.ellipse(m,(cx,cy),(int(w*.14),int(h*.11)),0,0,360,255,-1)
        sm=cv.resize(main,(w//4,h//4),interpolation=cv.INTER_AREA); mm=cv.resize(m,(w//4,h//4),interpolation=cv.INTER_NEAREST)
        inp=cv.resize(cv.inpaint(sm,mm,5,cv.INPAINT_TELEA),(w,h),interpolation=cv.INTER_CUBIC)
        ed=np.where(m[...,None]>0,inp,main)
        r['inpaint_big']=EM.compare(ed,best.image).verdict; r['inpaint_small']=EM.compare(ed,small.image).verdict
        # crop to 70%
        cr=main[int(h*.1):int(h*.8),int(w*.2):int(w*.9)]
        r['crop_big']=EM.compare(cr,best.image).verdict; r['crop_small']=EM.compare(cr,small.image).verdict
        # paste a 3% patch from elsewhere
        ph,pw=int(h*.17),int(w*.17); ed2=main.copy(); ed2[int(h*.6):int(h*.6)+ph,int(w*.1):int(w*.1)+pw]=main[int(h*.1):int(h*.1)+ph,int(w*.7):int(w*.7)+pw]
        r['paste_big']=EM.compare(ed2,best.image).verdict; r['paste_small']=EM.compare(ed2,small.image).verdict
        r['small_size']=small.image.shape[:2]
        return os.path.basename(f), r
    except Exception as e: return os.path.basename(f), 'ERR '+repr(e)[:200]
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(one,fs))
    json.dump(R,open(S+'/emb_eval.json','w'))
    from collections import Counter
    ok=[r for _,r in R if isinstance(r,dict)]
    print('files',len(R),'with images',len(ok),'none',sum(r is None for _,r in R),'err',[x for x in R if isinstance(x[1],str)])
    print('clean verdicts',Counter(v for r in ok for v in r['clean']))
    for k in ('inpaint_big','inpaint_small','crop_big','crop_small','paste_big','paste_small'): print(k,Counter(r[k] for r in ok))
