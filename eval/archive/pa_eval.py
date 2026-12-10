import cv2 as cv, numpy as np, glob
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import hide as H, hide_adaptive as A, stego_lsb as SL
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
SH=(0.05,0.1,0.25,0.5,1.0); BPP=(0.05,0.1,0.2,0.4)
def one(f):
    im=cv.resize(cv.imread(f),(800,600),interpolation=cv.INTER_AREA)
    if im.max()<20: return None
    rng=np.random.default_rng(7); r={}
    idx,pal=H.to_palette(im,256); cap=idx.size//8-4
    for order in ('colour path','luminance'):
        r[('pal clean',order)]=H.verify_palette(H.palette_png(idx,pal),order)[0]
        for pw in ('','pw'):
            for sh in SH:
                msg=bytes(rng.integers(0,256,int(cap*sh),dtype=np.uint8))
                o=H.palette_embed(idx,pal,msg,order,pw)
                r[('pal',order,pw,sh)]=H.verify_palette(H.palette_png(o,pal),order)[0]
    r[('lsb clean',)]=bool(SL.analyse(im).flagged)
    n=min(im.size,A.MAX_ELEMENTS)
    for b in BPP:
        msg=bytes(rng.integers(0,256,int(b*n/8),dtype=np.uint8))
        o,ch,_=A.embed(im,msg,'pw',rng); r[('stc',b)]=bool(SL.analyse(o).flagged); r[('stc ok',b)]=A.extract(o,'pw')==msg
        o=H.keyed_write(im,msg,'pw',matching=False,rng=rng); r[('lsbr',b)]=bool(SL.analyse(o).flagged)
        o=H.keyed_write(im,msg,'pw',matching=True,rng=rng); r[('lsbm',b)]=bool(SL.analyse(o).flagged)
    return r
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[1::3][:31]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    print('n',len(R))
    for k in R[0]: print(k, sum(r[k] for r in R))
