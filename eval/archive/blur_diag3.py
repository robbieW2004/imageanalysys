import json, numpy as np, cv2 as cv
from sklearn.metrics import roc_auc_score
from scipy.ndimage import median_filter
from gui.sherloq_app.core import blur as B
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
D=S+'/bench_blur'
man=json.load(open(D+'/manifest.json'))
def fill(grid, s=1.5):
    ok=np.isfinite(grid).astype(np.float32); g=np.nan_to_num(grid).astype(np.float32)
    num=cv.GaussianBlur(g*ok,(0,0),s); den=cv.GaussianBlur(ok,(0,0),s)
    out=np.where(den>0.05, num/np.maximum(den,1e-6), np.nan)
    return np.where(ok>0, grid, out)
def ring(grid, R):
    # median of measured cells in a (2R+1) window ignoring nan
    from scipy.ndimage import generic_filter
    return generic_filter(grid, lambda v: np.nanmedian(v) if np.isfinite(v).sum()>=4 else np.nan, size=2*R+1, mode='constant', cval=np.nan)
variants={}
for it in man:
    t=it['type']
    if t not in ('blur','sharpen','splice'): continue
    img=cv.imread(D+'/'+it['image']); m=cv.imread(D+'/'+it['mask'],0)>127
    r=B.analyse(img)
    gh,gw=r.sigma.shape
    mc=cv.resize(m.astype(np.float32),(gw,gh),interpolation=cv.INTER_AREA)>0.5
    if mc.sum()==0 or mc.all(): continue
    for name,grid,sgn in [('blur',np.log(np.maximum(r.sigma,0.3)),0),('sharp',r.overshoot,0)]:
        for fv in (1,):
            g=fill(grid) if fv else grid.copy()
            for ref in ('R10',):
                if ref=='global': base=np.nanmedian(g)
                else: base=ring(g,int(ref[1:]))
                for sg in ('abs','pos','neg'):
                    d={'abs':np.abs(g-base),'pos':g-base,'neg':base-g}[sg]; d=np.nan_to_num(d,nan=-9)
                    variants.setdefault((t,name,fv,ref,sg),[]).append(roc_auc_score(mc.ravel(),d.ravel()))
for k,v in sorted(variants.items()): print(k, round(float(np.mean(v)),3))
