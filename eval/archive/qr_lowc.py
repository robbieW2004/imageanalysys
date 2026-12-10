import cv2 as cv, numpy as np, glob
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
enc=cv.QRCodeEncoder.create(); det=cv.QRCodeDetector(); aru=cv.QRCodeDetectorAruco()
def qr(text, module): return cv.resize(enc.encode(text),None,fx=module,fy=module,interpolation=cv.INTER_NEAREST)
def views(g):
    g=g.astype(np.float32); out={}
    for s in (2,4,8):
        bg=cv.GaussianBlur(g,(0,0),s*2)
        r=cv.GaussianBlur(g,(0,0),0.7)-bg
        out[f'res{s}']=((r>0)*255).astype(np.uint8)
    cl=cv.createCLAHE(clipLimit=40,tileGridSize=(16,16)).apply(g.astype(np.uint8)); out['clahe']=cl
    return out
files=sorted(glob.glob(S+'/cam/real/*.jpg'))[:30]
for amp in (2,4,8):
  for module in (3,6):
    hits={}; n=0
    for i,f in enumerate(files):
        im=cv.imread(f,0)
        if im is None: continue
        im=cv.resize(im,(1600,1200),interpolation=cv.INTER_AREA); n+=1
        q=qr(f'id {i} amp {amp}',module); h,w=q.shape; y,x=200+i*13%500,300+i*29%700
        st=im.astype(np.int16); st[y:y+h,x:x+w]+=np.where(q>0,amp,-amp); st=np.clip(st,0,255).astype(np.uint8)
        for k,v in views(st).items():
            ok,txt,_,_=aru.detectAndDecodeMulti(v)
            if ok and any(t.startswith(f'id {i} ') for t in txt): hits[k]=hits.get(k,0)+1
        any_hit=0
    print('amp',amp,'module',module,'n',n,hits)
