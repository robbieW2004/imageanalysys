import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hide as H, hidden_codes as HC
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
exec(open(S+'/faint3.py').read().split('def one')[0].split("P=")[1].join(["P=",""]) if False else "")
f=sorted(glob.glob(S+'/cam/real/*.jpg'))[5]
im=cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA)
m=H.qr_mask('faint mark',6); g=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32)
hh,ww=m.shape; v=cv.blur(g**2,(ww,hh))-cv.blur(g,(ww,hh))**2
v=v[hh//2:g.shape[0]-(hh-hh//2)+1, ww//2:g.shape[1]-(ww-ww//2)+1]; y,x=np.unravel_index(int(np.argmin(v)),v.shape)
print(f, y,x, v.min(), g[y:y+hh,x:x+ww].mean(), g[y:y+hh,x:x+ww].std())
o=H.faint_overlay(im,m,8,int(y),int(x)); go=cv.cvtColor(o,cv.COLOR_BGR2GRAY).astype(np.float32)
r=cv.GaussianBlur(go,(0,0),0.7)-cv.GaussianBlur(go,(0,0),6)
c=((r>0)*255).astype(np.uint8)[max(0,y-50):y+hh+50, max(0,x-50):x+ww+50]
cv.imwrite(S+'/faint_view.png',np.hstack([c, cv.normalize(go[max(0,y-50):y+hh+50, max(0,x-50):x+ww+50],None,0,255,cv.NORM_MINMAX).astype(np.uint8)]))
d=HC._Detectors(); print(d.run(c,barcodes=False))
q=cv.QRCodeDetector(); print(q.detectAndDecode(c)[0])
