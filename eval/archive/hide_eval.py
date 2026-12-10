import cv2 as cv, numpy as np, glob, os
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import hide as H, stego_lsb, stego_text as ST
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA); r={}
    if im.max()<20: return None
    rng=np.random.default_rng(abs(hash(f))%2**32)
    m=H.qr_mask('https://example.org/'+os.path.basename(f),3); y,x=H.busiest_position(im,m.shape)
    for k,(ch,b,inv) in {'qr_r0':('Red',0,False),'qr_g1i':('Green',1,True),'qr_a':('Alpha',0,False),'qr_b3':('Blue',3,False)}.items():
        r[k]=H.verify_codes(H.hide_mask_in_plane(im,m,ch,b,y,x,inv),'https://example.org/'+os.path.basename(f))[0]
    m1=H.qr_mask('one pixel',1); r['qr_1px']=H.verify_codes(H.hide_mask_in_plane(im,m1,'Red',0,y,x,False),'one pixel')[0]
    e,d=H.ean13_mask('590123412345',3,100); r['ean']=H.verify_codes(H.hide_mask_in_plane(im,e,'Blue',0,50,50,False),d)[0]
    msg=bytes(rng.integers(32,127,500,dtype=np.uint8))
    ok=0
    for ch in ('RGB','BGR','G'):
        for bits in ('b1','b2','b1+b2'):
            for order in ('rows','columns'):
                o=H.lsb_write(im,msg,ch,bits,order,True,False); ok+=H.verify_lsb(H.png_bytes(o),msg)[0]
    r['lsb_layouts']=ok/18
    pw=H.keyed_write(im,msg,'pw',rng=rng); r['keyed']=H.keyed_read(pw,'pw')==msg and H.keyed_read(pw,'px') is None
    for amp in (3,4):
        o,_,dec=H.faint_qr(im,'faint mark',3,amp); r[f'faint{amp}']=dec and H.verify_codes(o,'faint mark')[0]
    return r
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[::3][:30]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    for k in R[0]:
        if R[0][k] is None: continue
        print(k, np.mean([r[k] for r in R]), len(R))
