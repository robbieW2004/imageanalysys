import os, sys, numpy as np, cv2 as cv
from datetime import datetime, timezone
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
from PIL import Image
app = QApplication([])
from gui.sherloq_app.core import sun
from gui.sherloq_app.tools.various.geometry import GeometryWidget
S = sys.argv[1]
W, H = 1200, 800
f35 = 28; f = sun.focal_from_35mm(f35, W, H); K = sun.intrinsics(W, H, f)
lat, lon = 52.37, 4.90
t_true = datetime(2024, 6, 21, 15, 30, tzinfo=timezone.utc)
el, az = sun.solar_position(t_true, lat, lon)
heading = 200.0  # camera faces SSW
print(f"true sun: elevation {el:.1f}, azimuth {az:.1f}; camera heading {heading}")
# world: x east, y north, z up; camera at (0,0,1.6), heading `heading`, pitch -12
hr, pr = np.radians(heading), np.radians(-12)
fwd = np.array([np.sin(hr), np.cos(hr), 0.0]); right = np.array([np.cos(hr), -np.sin(hr), 0.0]); up = np.array([0, 0, 1.0])
fwd_p = np.cos(pr) * fwd + np.sin(pr) * up; down_p = np.cross(fwd_p, right)
R = np.stack([right, down_p, fwd_p])  # rows: camera axes in world
C = np.array([0, 0, 1.6])
def proj(X):
    p = K @ R @ (np.asarray(X) - C); return p[:2] / p[2]
e, a = np.radians(el), np.radians(az)
s = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
img = np.zeros((H, W, 3), np.uint8); img[:] = (90, 150, 110)
pairs = []
rng = np.random.default_rng(1)
for _ in range(5):
    base = C + fwd * rng.uniform(6, 14) + right * rng.uniform(-5, 5); base[2] = 0
    top = base + [0, 0, rng.uniform(1.0, 2.5)]
    tip = top - s * (top[2] / s[2])
    pb, pt, ps = proj(base), proj(top), proj(tip)
    cv.line(img, tuple(pb.astype(int)), tuple(ps.astype(int)), (40, 70, 50), 6)
    cv.line(img, tuple(pb.astype(int)), tuple(pt.astype(int)), (60, 60, 60), 5)
    pairs.append((ps, pt, pb))
def save(path, when):
    exif = Image.Exif(); sub = exif.get_ifd(0x8769)
    sub[0x9003] = when.strftime("%Y:%m:%d %H:%M:%S"); sub[0x9011] = "+00:00"; sub[0xA405] = f35
    g = exif.get_ifd(0x8825)
    def dms(v): v = abs(v); d = int(v); m = int((v - d) * 60); return (float(d), float(m), (v - d - m / 60) * 3600)
    g[1], g[2], g[3], g[4] = "N", dms(lat), "E", dms(lon); g[16], g[17] = "T", heading
    Image.fromarray(img[..., ::-1]).save(path, exif=exif, quality=92)
for name, when in [("sun_true.jpg", t_true), ("sun_shifted.jpg", t_true.replace(hour=12))]:
    p = f"{S}/{name}"; save(p, when)
    w = GeometryWidget(cv.imread(p), p)
    w.add_shadow.setChecked(True)
    for ps, pt, pb in pairs: w._on_click(*ps); w._on_click(*pt)
    w.add_line.setChecked(True)
    for ps, pt, pb in pairs: w._on_click(*pb); w._on_click(*pt)
    w.vertical_combo.setCurrentIndex(1)
    print("==", name, "| shadows:", w.shadow_result.text()[:60])
    print("   ", w.sun_result.text().replace("<br>", "\n    "))
    if name == "sun_true.jpg":
        w.resize(1500, 900); w.show(); app.processEvents(); w.view.zoom_fit(); app.processEvents()
        w.grab().save(f"{S}/sun_check.png")
