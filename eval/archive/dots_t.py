import cv2 as cv, numpy as np, glob
from gui.sherloq_app.core import hide as H
img=np.full((960,1320,3),(238,243,246),np.uint8)
for y in range(100,900,110): cv.putText(img,"invoice total 1234.56 paid",(40,y),cv.FONT_HERSHEY_SIMPLEX,1.3,(30,30,30),2,cv.LINE_AA)
g=H.docucolor_grid(42,14,9,11,2024,"123456")
for dpi in (300,600):
    for s in (15,25,40):
        o=H.tracking_dots(img,g,dpi,strength=s)
        o=cv.imdecode(cv.imencode('.jpg',cv.GaussianBlur(o,(0,0),0.7),[cv.IMWRITE_JPEG_QUALITY,90])[1],1)
        print(dpi,s,H.verify_dots(o,dpi,(42,14,9,11,2024,'123456'))[0])
for dpi,s in ((600,40),(300,40)):
    o=H.tracking_dots(img,g,dpi,strength=s)
    from gui.sherloq_app.core import trackdots as TD
    r=TD.analyse(o,dpi); print(dpi,s,len(r.dots), r.on_lattice.sum() if len(r.dots) else 0, r.tile.shape if r.tile is not None else None, r.summary()[:600])
