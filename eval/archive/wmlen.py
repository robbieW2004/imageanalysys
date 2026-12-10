import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import invisible_wm as W
fs=sorted(glob.glob('/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/cam/real/*.jpg'))[:4]
for nbytes in (4,8,12,16,20,24,32):
    ok=0
    for f in fs:
        im=cv.resize(cv.imread(f),(800,600),interpolation=cv.INTER_AREA)
        data=bytes(np.random.default_rng(nbytes).integers(32,127,nbytes,dtype=np.uint8))
        bits=np.unpackbits(np.frombuffer(data,np.uint8)); o=W.embed(im,bits); r=W.analyse(o)
        ok+= r.bits is not None and len(r.bits)==len(bits) and np.array_equal(np.asarray(r.bits)%2,bits)
    print(nbytes,ok,len(fs), r.length)
