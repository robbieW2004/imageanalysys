import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
app = QApplication([]); app.setApplicationName("Sherloq"); app.setApplicationVersion("test")
import gui.sherloq_app.main as M
from gui.sherloq_app.core.utility import load_image
win = M.MainWindow()
f, b, img = load_image(win, sys.argv[1]); win.initialize(f, b, img)
tree = win.tree_widget
for gi in range(tree.topLevelItemCount()):
    g = tree.topLevelItem(gi)
    for ti in range(g.childCount()):
        if g.child(ti).text(0) in ("Processing History", "Claims vs Evidence"):
            win.open_tool(g.child(ti), None)
# also close the tool windows themselves first, dropping the widgets
for sw in win.mdi_area.subWindowList():
    sw.close()
win.show()
QTimer.singleShot(50, win.close)
QTimer.singleShot(100, app.quit)
app.exec()
print("closed cleanly")
