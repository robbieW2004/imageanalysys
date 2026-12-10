import sys, glob, io, time, numpy as np, cv2 as cv
from PIL import Image
from gui.sherloq_app.core import stego_jpeg as SJ
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def jpeg(px, q=None, table=None):
    b=io.BytesIO(); Image.fromarray(px.astype(np.uint8),'L').save(b,'JPEG',**({'qtables':[[int(x) for x in table.ravel()]]} if table is not None else {'quality':q})); return b.getvalue()
files=sorted(glob.glob(S+'/cam/real/*.jpg'))
mode=sys.argv[1]
res={}
for f in files:
    try: im=cv.imread(f,0)
    except Exception: continue
    if im is None: continue
    if mode=='native':
        pil=Image.open(f); t=np.array(pil.quantization[0]).reshape(8,8)
        t0=time.time(); r=SJ.analyse(cv.imread(f), t); dt=time.time()-t0
        res.setdefault('native',[]).append((r.og_score,r.og_slope)); 
        if r.og_score>0.2 or not r.og_measurable: print(f.split('/')[-1][:25], round(r.og_score,2), round(r.og_slope,3), round(dt,1))
        continue
    q=int(mode); side=int(sys.argv[2]) if len(sys.argv)>2 else 512
    im=cv.resize(im,(side,int(side*im.shape[0]/im.shape[1])//8*8),interpolation=cv.INTER_AREA)
    cover=jpeg(im,q=q); t=np.array(Image.open(io.BytesIO(cover)).quantization[0]).reshape(8,8)
    y=cv.imdecode(np.frombuffer(cover,np.uint8),0).astype(np.float32); coef,_=SJ.coefficients(y,t)
    for rate in (0,0.25,0.5,1.0):
        data=cover if rate==0 else jpeg(SJ._idct_blocks(SJ.outguess_embed(coef,rate,np.random.default_rng(99)),t,y.shape),table=t)
        r=SJ.analyse(cv.imdecode(np.frombuffer(data,np.uint8),0),t)
        res.setdefault(rate,[]).append((r.og_score,r.og_slope))
for k,v in res.items():
    v=np.array(v); m=v[:,1]>=SJ.OG_MIN_SLOPE; s=v[m,0]
    print(mode,k,'n',len(v),'measurable',m.sum(),'mean %.2f min %.2f p10 %.2f p90 %.2f max %.2f flag %.2f strong %.2f'%(s.mean(),s.min(),np.percentile(s,10),np.percentile(s,90),s.max(),(s>=SJ.OG_FLAG).mean(),(s>=SJ.OG_STRONG).mean()))
