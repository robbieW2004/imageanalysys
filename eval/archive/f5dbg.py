import sys; sys.path.insert(0,'tests')
import numpy as np, glob, cv2 as cv
from test_hide_jpeg import _photo
from gui.sherloq_app.core import jpeg_codec as J, hide_jpeg as HJ
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
for name,im in [('synth',_photo(6,(480,640))),('cam',cv.resize(cv.imread(sorted(glob.glob(S+'/cam/real/*.jpg'))[3]),(640,480)))]:
    for q in (85,):
        j=J.from_image(im,q); c,ac=HJ._coef_view(j); nz=c[ac]; nz=nz[nz!=0]
        print(name,'nonzero',len(nz),'ones share %.2f'%np.mean(np.abs(nz)==1))
        for L in (20,210,1000):
            j=J.from_image(im,q); k,ch=HJ.f5_embed(j,bytes(L),'pw'); print('  ',L,'k',k,'changes',ch,'plain would',(32+8*L)//2)
