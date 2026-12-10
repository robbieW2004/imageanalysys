import sys, cv2 as cv, numpy as np, glob
sys.path.insert(0, "/home/user/imageanalysys")
from gui.sherloq_app.core import copymove as C
def hp_tex(g, r=8, s=1.5):
    hp = g - cv.GaussianBlur(g, (0, 0), s); k=(2*r+1,)*2
    return np.sqrt(np.maximum(cv.blur(hp*hp, k) - cv.blur(hp, k)**2, 0))
for name in ["FujiFilm_FinePixS5500.jpg","Canon_EOS_100D.jpg","Canon_EOS_600D.jpg","Apple_iPhone_6.jpg"]:
    img=cv.imread("cam/real/"+name); g=C._gray(img); f=(C.WORK_PIXELS/g.size)**.5; g=cv.resize(g,None,fx=f,fy=f,interpolation=cv.INTER_AREA)
    cm=C.analyse(img); m=cv.resize(cm.mask().astype(np.uint8),(g.shape[1],g.shape[0]),interpolation=cv.INTER_NEAREST).astype(bool)
    t=C.texture(g); h=hp_tex(g)
    print(name, "valid sd>2", (t>2).mean().round(2), "hp quantiles", np.percentile(h,[10,25,50]).round(2), "in detection hp", np.percentile(h[m],[10,50,90]).round(2) if m.any() else "-")
