import glob, numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import stego_jpeg as SJ
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    try:
        pil=Image.open(f); t=np.array(pil.quantization[0]).reshape(8,8); pil.draft('YCbCr',pil.size)
        a=np.asarray(pil); y=(a[:,:,0] if a.ndim==3 else a).astype(np.float32)
        _,e=SJ.coefficients(y,t); o=SJ.outguess_score(y,t)
        return f.split('/')[-1][:24], int(t[0,0]), e, *o
    except Exception as ex: return None
if __name__=='__main__':
  with ProcessPoolExecutor(4) as ex: rows=[r for r in ex.map(one, sorted(glob.glob(S+'/cam/real/*.jpg'))) if r]
  for r in rows:
      if r[3]>0.2: print('%-24s q00 %d err %.3f score %.2f slope %.3f spread %.3f'%r)
  R=np.array([r[2:] for r in rows])
  for ms in (0.015,0.02,0.03,0.04):
      m=R[:,2]>=ms; print(ms,'measurable',m.sum(),'of',len(R),'flag',(R[m,1]>=0.3).sum(),'max %.2f'%R[m,1].max())
