import cv2 as cv, numpy as np, glob, time
from gui.sherloq_app.core import jpeg_codec as J, hide_jpeg as HJ
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
rng=np.random.default_rng(1)
for f in sorted(glob.glob(S+'/cam/real/*.jpg'))[:6]:
    data=open(f,'rb').read(); t=time.time(); j=J.read(data); tr=time.time()-t
    cap=HJ.capacity(j,'F5'); pay=bytes(rng.integers(0,256,cap,dtype=np.uint8))
    t=time.time(); 
    try: HJ.embed(j,'F5',pay,'pw'); ok=HJ.extract(j,'F5','pw')==pay
    except ValueError as e: ok=str(e)
    te=time.time()-t; t=time.time(); out=J.write(j); tw=time.time()-t
    print(f.split('/')[-1], j.width, j.height, 'read %.1f embed %.1f write %.1f'%(tr,te,tw), cap, ok)
