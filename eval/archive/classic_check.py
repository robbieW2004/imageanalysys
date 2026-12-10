import cv2 as cv, numpy as np, glob
from gui.sherloq_app.tools.hiding.methods import HideClassicWidget as W
from gui.sherloq_app.core import gen_metadata, invisible_wm, stego_bpcs, stego_pvd
im=cv.imread(sorted(glob.glob('/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/cam/real/*.jpg'))[3]); im=cv.resize(im,(800,600),interpolation=cv.INTER_AREA)
msg="Meet at the old mill at nine. "*3; data=msg.encode()
o=stego_pvd.embed(im,data,"G"); print('pvd', msg in W._pvd(o))
o=im.copy(); o[:,:,1]=stego_bpcs.embed(im[:,:,1],data); print('bpcs', msg in W._bpcs(o), stego_bpcs.analyse(o).stream[:40])
rgba=gen_metadata.embed_stealth(cv.cvtColor(im,cv.COLOR_BGR2RGB),msg,"alpha",True); print('stealth',W._stealth(rgba,msg)[0])
bits=np.unpackbits(np.frombuffer(data[:32],np.uint8)); o=invisible_wm.embed(im,bits); print('wm',W._wm(o,bits))
