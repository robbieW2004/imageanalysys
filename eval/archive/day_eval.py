import sys, glob, shutil, os, numpy as np
sys.path.insert(0, "/home/user/imageanalysys")
from datetime import timedelta
from gui.sherloq_app.core import daylight as D, sun
S = sys.argv[1]
files = sorted(glob.glob(S + "/cam/real/*.jpg"))
evs = []; rows = []
for f in files:
    e = D.read_exposure(f)
    if e is None: continue
    ev = e.ev100 if e.ev100 is not None else e.ev_brightness
    evs.append(ev)
    cap = sun.read_capture(f)
    if not cap.has_place or not cap.times_utc(): continue
    r = D.check(f, cap)
    shifted = []
    for h in (12, 6, -6, 9, -9):
        c2 = sun.read_capture(f)
        if c2.gps_time: c2.gps_time += timedelta(hours=h)
        if c2.local_time: c2.local_time += timedelta(hours=h)
        shifted.append(D.check(f, c2).status)
    rows.append((os.path.basename(f)[:30], round(r.ev, 1), [round(e, 0) for _, e in r.times], r.status, shifted, e.flash))
print("EV100 over", len(evs), "photos: percentiles", np.round(np.percentile(evs, [0, 10, 50, 90, 100]), 1))
for r in rows: print(r)
st = [r[3] for r in rows]; print("true time:", {k: st.count(k) for k in set(st)})
for j, h in enumerate((12, 6, -6, 9, -9)):
    s = [r[4][j] for r in rows]; print(f"shift {h:+d} h:", {k: s.count(k) for k in set(s)})
