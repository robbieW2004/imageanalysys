import glob, numpy as np, cv2 as cv
from PIL import Image
from gui.sherloq_app.core import stego_jpeg as SJ
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
for n in ['Apple_iPhone_4S','Nikon_D60','Olympus_E-10','Samsung_GT-I9100','Canon_EOS_20D_(3)','Sony_DSC-H9']:
    f=glob.glob(S+'/cam/real/'+n+'*.jpg')[0]
    pil=Image.open(f); t=np.array(pil.quantization[0]).reshape(8,8)
    pil.draft('YCbCr',pil.size); print(pil.mode, pil.size)
    y=np.asarray(pil)[:,:,0].astype(np.float32) if pil.mode=='YCbCr' else None
    y2=SJ.luminance(cv.imread(f))
    _,e1=SJ.coefficients(y,t); _,e2=SJ.coefficients(y2,t)
    print(n, t[0,:4], 'err Y %.3f lum %.3f'%(e1,e2), 'og Y', [round(x,3) for x in SJ.outguess_score(y,t)], 'lum', [round(x,3) for x in SJ.outguess_score(y2,t)])
