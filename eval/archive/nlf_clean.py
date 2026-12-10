import sys, glob, cv2 as cv, numpy as np
sys.path.insert(0, sys.argv[1]); import nlf_lib as L
for f in sorted(glob.glob(sys.argv[1] + '/cam/real/*.jpg')):
    r = L.analyse(cv.imread(f))
    z = r['z']; f_ = np.isfinite(z)
    d = r['d'][f_]
    print(f.split('/')[-1][:26].ljust(26), f"ok {r['ok'].mean():.2f} dmin {d.min():+.2f} dmax {d.max():+.2f} lo {(d<-0.5).mean():.3f} hi {(d>0.5).mean():.3f}  floor {r['v'].min():.2f} mad {r['mad']:.2f} zmin {np.nanmin(z):+.1f} zmax {np.nanmax(z):+.1f} lo<-4 {(z[f_]<-4).mean():.3f} hi>4 {(z[f_]>4).mean():.3f}")
