import json, numpy as np, cv2 as cv, sys
from sklearn.metrics import roc_auc_score
from gui.sherloq_app.core import blur as B
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
D=S+'/bench_blur'
man=json.load(open(D+'/manifest.json'))
res={}
for it in man:
    if it['type'] not in ('blur','sharpen') : continue
    img=cv.imread(D+'/'+it['image']); m=cv.imread(D+'/'+it['mask'],0)>127
    r=B.analyse(img)
    c=r.cell; gh,gw=r.sigma.shape
    mc=cv.resize(m.astype(np.float32),(gw,gh),interpolation=cv.INTER_AREA)>0.5
    for name,grid in [('logsig',np.log(np.maximum(r.sigma,0.3))),('over',r.overshoot),('bz',r.blur_z),('sz',r.sharp_z)]:
        ok=np.isfinite(grid)
        g=grid[ok]; y=mc[ok]
        if y.sum()==0 or y.all(): continue
        res.setdefault((it['type'],name),[]).append((float(np.nanmedian(grid[mc&ok])) if (mc&ok).any() else np.nan, float(np.nanmedian(grid[~mc&ok])), roc_auc_score(y,g) if name in('logsig','over','bz','sz') else 0, int((mc&ok).sum()), int(mc.sum())))
for k,v in sorted(res.items()):
    a=np.array(v)
    print(k, 'in',np.nanmedian(a[:,0]).round(3),'out',np.median(a[:,1]).round(3),'cellAUC',np.median(a[:,2]).round(2), 'measured cells in mask', np.median(a[:,3]), 'of', np.median(a[:,4]))
