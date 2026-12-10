import sys, glob, io, numpy as np, cv2 as cv
from PIL import Image
sys.path.insert(0,S:='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad')
from og_proto import outguess, decode, blockiness, write
from gui.sherloq_app.core import stego_jpeg as SJ
def p2(y, table, seeds=(1,2,3)):
    h,w=y.shape[0]//8*8, y.shape[1]//8*8; y=y[:h,:w]
    coef,_=SJ.coefficients(y,table)
    yc=y[4:,4:]; yc=yc[:yc.shape[0]//8*8,:yc.shape[1]//8*8]
    cc,_=SJ.coefficients(yc,table)
    BS=blockiness(decode(coef,table,y.shape)); BC=blockiness(decode(cc,table,yc.shape))
    vals=[]
    for s in seeds:
        BS1=blockiness(decode(outguess(coef,1.0,np.random.default_rng(s)),table,y.shape))
        BC1=blockiness(decode(outguess(cc,1.0,np.random.default_rng(s)),table,yc.shape))
        vals.append(((BC1-BC)-(BS1-BS))/(BC1-BC))
    return float(np.mean(vals))
mode=sys.argv[1]
files=sorted(glob.glob(S+'/cam/real/*.jpg'))
res={}
if mode=='native':
    for f in files[:40]:
        pil=Image.open(f); t=np.array(pil.quantization[0]).reshape(8,8)
        y=SJ.luminance(cv.imread(f))
        cy,cx=y.shape[0]//2//8*8, y.shape[1]//2//8*8
        y=y[cy-512:cy+512, cx-512:cx+512]
        print(f.split('/')[-1][:22], int(t[0,0]), round(p2(y,t),3), flush=True)
else:
    q=int(mode)
    out={r:[] for r in (0,0.25,0.5,1.0)}
    for f in files[:40]:
        im=cv.imread(f,0); im=cv.resize(im,(512,int(512*im.shape[0]/im.shape[1])//8*8),interpolation=cv.INTER_AREA)
        cover=write(im,None,q=q); table=np.array(Image.open(io.BytesIO(cover)).quantization[0]).reshape(8,8)
        y=cv.imdecode(np.frombuffer(cover,np.uint8),0).astype(np.float32); coef,_=SJ.coefficients(y,table)
        for r in out:
            data=cover if r==0 else write(decode(outguess(coef,r,np.random.default_rng(7)),table,y.shape),table)
            ys=cv.imdecode(np.frombuffer(data,np.uint8),0).astype(np.float32)
            out[r].append(p2(ys,table))
    for r,v in out.items():
        v=np.array(v); print(q, r, 'mean %.2f min %.2f p10 %.2f p90 %.2f max %.2f'%(v.mean(),v.min(),np.percentile(v,10),np.percentile(v,90),v.max()))
