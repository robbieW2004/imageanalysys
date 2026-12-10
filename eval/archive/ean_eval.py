import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hide as H
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA); r={}
    if im.max()<20: return None
    for mod,h in ((3,100),(4,140),(5,150),(6,180)):
        e,d=H.ean13_mask('590123412345',mod,h); y,x=H.busiest_position(im,e.shape)
        r[(mod,h)]=H.verify_codes(H.hide_mask_in_plane(im,e,'Blue',0,y,x,False),d)[0]
    return r
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[::3][:30]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    for k in R[0]: print(k, sum(r[k] for r in R), len(R))
