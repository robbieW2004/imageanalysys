import os, sys, importlib.abc
os.environ["QT_QPA_PLATFORM"] = "offscreen"
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("torch", "xgboost", "magic"):
            raise ImportError(f"DLL load failed while importing {name} (simulated)")
sys.meta_path.insert(0, Block())
from PySide6.QtWidgets import QApplication, QMessageBox
app = QApplication([]); app.setApplicationName("Sherloq"); app.setApplicationVersion("test")
shown = []
QMessageBox.critical = staticmethod(lambda *a, **k: shown.append(a[2]) or QMessageBox.Ok)
import gui.sherloq_app.main as M
from gui.sherloq_app.core.utility import load_image
from gui.sherloq_app.core.filetype import mime_type, backend
win = M.MainWindow()
f, b, img = load_image(win, sys.argv[1]); win.initialize(f, b, img)
print("started; MIME", mime_type(sys.argv[1]), "via", backend())
tree = win.tree_widget
for gi in range(tree.topLevelItemCount()):
    g = tree.topLevelItem(gi)
    for ti in range(g.childCount()):
        if g.child(ti).text(0) in ("File Digest", "Composite Splicing", "Median Filtering"):
            win.open_tool(g.child(ti), None); app.processEvents()
print("opened:", [w.windowTitle() for w in win.mdi_area.subWindowList()])
print("error dialogs:", shown)
