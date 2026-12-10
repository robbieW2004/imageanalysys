import numpy as np, glob, time
from gui.sherloq_app.core import jpeg_codec as J
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
for f in sorted(glob.glob(S+'/cam/real/*.jpg'))[:4]:
    data=open(f,'rb').read(); j=J.read(data); t=time.time(); out=J.write(j); tw=time.time()-t
    print(f.split('/')[-1],'write %.1f'%tw, np.abs(J.decode(out).astype(int)-J.decode(data)).max())
