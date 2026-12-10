import sys; sys.path.insert(0, "/home/user/imageanalysys")
import numpy as np, cv2 as cv
from gui.sherloq_app.core import lighting as LT
rng = np.random.default_rng(3)
def render(angle, elev, spec, tex, r=80, size=260):
    yy, xx = np.mgrid[0:size, 0:size].astype(float); c = size/2
    a, e = np.radians(angle), np.radians(elev)
    L = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])
    dx, dy = (xx-c)/r, (c-yy)/r; inside = dx**2+dy**2 < 1; dz = np.sqrt(np.clip(1-dx**2-dy**2, 0, 1))
    nl = dx*L[0]+dy*L[1]+dz*L[2]
    H = L + np.array([0,0,1]); H /= np.linalg.norm(H)
    sp = np.clip(dx*H[0]+dy*H[1]+dz*H[2], 0, 1)**40
    alb = 1 + tex*cv.GaussianBlur(rng.normal(0,1,(size,size)),(0,0),3)*3
    bg = 60 + 40*cv.GaussianBlur(rng.normal(0,1,(size,size)),(0,0),8)*8
    img = np.where(inside, alb*(150*np.clip(nl,0,None)+35) + spec*200*sp, bg)
    img = np.clip(img + rng.normal(0,2,img.shape),0,255).astype(np.uint8)
    img = cv.imdecode(cv.imencode(".jpg", np.stack([img]*3,-1), [cv.IMWRITE_JPEG_QUALITY, 85])[1], 1)
    return img, c, r
def trace(c, r, start, stop, n, jitter, rerr):
    t = np.radians(np.linspace(start, stop, n)); rr = r*(1+rerr)
    return [(c+rr*np.cos(a)+rng.normal(0,jitter), c-rr*np.sin(a)+rng.normal(0,jitter)) for a in t]
for spec, tex, jitter, rerr, span in [(0,0,0,0,200),(0,0.1,1,0,200),(0.5,0.1,1.5,0,200),(0,0.1,1.5,0.03,200),(0,0.1,1.5,-0.03,200),(0,0.1,1.5,0,120),(0.5,0.2,2,0.02,120)]:
    errs=[]; sig=[]; bad=0
    for k in range(40):
        ang = rng.uniform(-180,180); el = rng.uniform(0,60)
        img, c, r = render(ang, el, spec, tex)
        mid = ang + rng.uniform(-40,40)
        e = LT.estimate(img, LT.Contour(trace(c, r, mid-span/2, mid+span/2, 10, jitter, rerr)))
        if not e.ok: bad+=1; continue
        errs.append(LT.angle_difference(e.angle, ang)); sig.append(e.sigma)
    errs=np.array(errs)
    print(f"spec {spec} tex {tex} jitter {jitter} radius err {rerr:+.2f} span {span}: median err {np.median(errs):.1f} p90 {np.percentile(errs,90):.1f} max {errs.max():.1f} | median sigma {np.median(sig):.1f} | unusable {bad}/40 | err>2sigma+25: {(errs>25+2*np.array(sig)).sum()}")
