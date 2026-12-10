import sys, time, numpy as np
sys.path[:0] = ["/home/user/imageanalysys", "/home/user/imageanalysys/tests"]
from PySide6.QtWidgets import QApplication
app = QApplication([])
from test_lighting import _scene, _outline
from gui.sherloq_app.tools.various.lighting import LightingWidget
img, spheres = _scene([(40, 30), (45, 10), (160, 20)])
w = LightingWidget(img); w.resize(1300, 600); w.show()
w.add_button.setChecked(True)
for cx, cy, r in spheres:
    for p in _outline(cx, cy, r + 2, 0, 300, 10): w._on_click(*p)
    w._finish()
for _ in range(10): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1] + "/lt_widget.png")
print(w.result.text()); print([w.list.item(i).text() for i in range(w.list.count())])
