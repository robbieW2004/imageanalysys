import sys, cv2 as cv, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import copymove as C
outs=[]
for name in sys.argv[1:]:
    img=cv.imread("cam/real/"+name); cm=C.analyse(img)
    m=cm.mask(); vis=img.copy(); vis[m]=(vis[m]*0.4+np.array([0,0,255])*0.6).astype(np.uint8)
    for p in cm.pairs:
        x,y,w,h=p.box; cv.rectangle(vis,(x,y),(x+w,y+h),(0,255,255),max(2,img.shape[1]//400))
    print(name, [(p.region,p.partner,round(p.area*100,2),[round(v) for v in p.shift],round(p.angle),round(p.scale,2)) for p in cm.pairs])
    outs.append(cv.resize(vis,(800,int(800*img.shape[0]/img.shape[1]))))
H=max(o.shape[0] for o in outs); cv.imwrite("cm_fp.jpg", np.hstack([cv.copyMakeBorder(o,0,H-o.shape[0],0,4,cv.BORDER_CONSTANT) for o in outs]))
