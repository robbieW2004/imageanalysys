import sys, cv2 as cv, numpy as np
sys.path.insert(0, sys.argv[1]); import nlf_lib as L
outs=[]
for f in sys.argv[2:]:
    img = cv.imread(f); r = L.analyse(img)
    z = np.nan_to_num(r['d'], nan=0) * 4
    vis = np.clip(128 + z * 16, 0, 255).astype(np.uint8)
    col = cv.applyColorMap(vis, cv.COLORMAP_JET); col[~np.isfinite(r['z'])] = 0
    col = cv.resize(col, (img.shape[1], img.shape[0]), interpolation=cv.INTER_NEAREST)
    pair = np.hstack([img, cv.addWeighted(img, .4, col, .6, 0)])
    outs.append(cv.resize(pair, (1200, int(1200 * pair.shape[0] / pair.shape[1]))))
cv.imwrite(sys.argv[1] + '/nlf_vis.jpg', np.vstack(outs))
