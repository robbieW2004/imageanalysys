import sys, time, numpy as np
sys.path[:0] = ["/home/user/imageanalysys", "/home/user/imageanalysys/tests"]
from PySide6.QtWidgets import QApplication
app = QApplication([])
from test_geometry import _mirror_scene
from gui.sherloq_app.tools.various.geometry import GeometryWidget
w = GeometryWidget(np.full((600, 800, 3), 120, np.uint8), None); w.resize(1300, 900); w.show()
w.add_reflection.setChecked(True)
for c in _mirror_scene(fake=2):
    w._on_click(*c.shadow); w._on_click(*c.obj)
for _ in range(5): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1]); print(w.reflect_result.text()); print([w.reflect_list.item(i).text() for i in range(w.reflect_list.count())])
