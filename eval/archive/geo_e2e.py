import os, sys, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from gui.sherloq_app.tools.various.geometry import GeometryWidget
W, H = 900, 600
img = np.zeros((H, W, 3), np.uint8)
img[:250] = np.linspace(235, 170, 250)[:, None, None] * np.array([1.0, 0.85, 0.6])  # sky (BGR)
img[250:] = (70, 140, 110)  # ground
light = np.array([700.0, -300.0])  # projected light position (in front of camera)
poles = [(150, 520, 110), (330, 470, 90), (520, 560, 120), (760, 500, 100)]
shadows = []
for i, (x, y, hgt) in enumerate(poles):
    base, top = np.array([x, y], float), np.array([x, y - hgt], float)
    # shadow tip: on the line from light through top, extended past the top away from the light
    d = top - light
    tip = top + d * ((base[1] + 35 - top[1]) / d[1])
    if i == 2:  # doctored: shadow cast the wrong way
        tip = np.array([base[0] - 130, base[1] + 30])
    cv.line(img, tuple(base.astype(int)), tuple(tip.astype(int)), (35, 70, 55), 9)
    cv.line(img, tuple(base.astype(int)), tuple(top.astype(int)), (60, 60, 60), 7)
    cv.circle(img, tuple(top.astype(int)), 7, (40, 40, 200), -1)
    shadows.append((tip, top))
# a box with receding edges toward a vanishing point
vp = np.array([2000.0, 230.0])
fronts = [(380, 300), (380, 420), (450, 300), (450, 420)]
segs = []
for k, (x, y) in enumerate(fronts):
    a = np.array([x, y], float); b = a + (vp - a) * 0.12
    if k == 3:  # doctored edge
        b = a + np.array([140.0, -40.0])
    cv.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (30, 30, 30), 3)
    segs.append((a, b))
cv.imwrite(os.path.join(sys.argv[1], "geo_scene.png"), img)
w = GeometryWidget(img)
w.add_shadow.setChecked(True)
for tip, top in shadows:
    w._on_click(*tip); w._on_click(*top)
print("shadows:", w.shadow_result.text())
w.add_line.setChecked(True)
for a, b in segs:
    w._on_click(*a); w._on_click(*b)
print("lines:", w.line_result.text())
for i in range(w.line_list.count()): print("  ", w.line_list.item(i).text())
for i in range(w.shadow_list.count()): print("  ", w.shadow_list.item(i).text())
w.resize(1400, 700); w.show(); app.processEvents(); w.view.zoom_fit(); app.processEvents()
w.grab().save(os.path.join(sys.argv[1], "geo_inconsistent.png"))
# remove the suspects and show the consistent state
w.last_list = "shadow"; w.shadow_list.setCurrentRow(2); w._delete_selected()
w.last_list = "line"; w.line_list.setCurrentRow(3); w._delete_selected()
print("after delete:", w.shadow_result.text(), "|", w.line_result.text())
import json; d = w.to_dict(); w.from_dict(json.loads(json.dumps(d))); print("save/load roundtrip:", w.to_dict() == d)
app.processEvents(); w.grab().save(os.path.join(sys.argv[1], "geo_consistent.png"))
