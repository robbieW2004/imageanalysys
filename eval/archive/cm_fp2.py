import sys, cv2 as cv, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import copymove as C
outs=[]
for name in sys.argv[1:]:
    img=cv.imread("cam/real/"+name); s=(C.WORK_PIXELS/(img.shape[0]*img.shape[1]))**.5
    img=cv.resize(img,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    cm=C.analyse(img); m=cm.mask(); vis=img.copy(); vis[m]=(vis[m]*0.4+np.array([0,0,255])*0.6).astype(np.uint8)
    for p in cm.pairs:
        x,y,w,h=p.box; cv.rectangle(vis,(x,y),(x+w,y+h),(0,255,255),3)
    print(name, [(p.region,p.partner,round(p.area*100,2),[round(v) for v in p.shift],round(p.angle),round(p.scale,2)) for p in cm.pairs])
    outs.append(cv.resize(vis,(640,int(640*img.shape[0]/img.shape[1]))))
H=max(o.shape[0] for o in outs)
outs=[cv.copyMakeBorder(o,0,H-o.shape[0],0,4,cv.BORDER_CONSTANT) for o in outs]
rows=[np.hstack(outs[i:i+3]) for i in range(0,len(outs),3)]
W=max(r.shape[1] for r in rows); rows=[cv.copyMakeBorder(r,0,4,0,W-r.shape[1],cv.BORDER_CONSTANT) for r in rows]
cv.imwrite("cm_fp2.jpg", np.vstack(rows))
