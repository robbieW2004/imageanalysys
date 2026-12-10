import os, sys, gc, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.getcwd())
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import QEvent, QCoreApplication
app = QApplication([]); app.setApplicationName("Sherloq")
for n in ("critical", "warning", "information", "question"):
    setattr(QMessageBox, n, staticmethod(lambda *a, **k: QMessageBox.Ok))
import gui.sherloq_app.main as M
from gui.sherloq_app.core.utility import load_image
def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"): return int(l.split()[1]) / 1e6
win = M.MainWindow(); f, b, img = load_image(win, sys.argv[1]); win.initialize(f, b, img); app.processEvents()
SKIP = set(sys.argv[2].split(","))
def settle():
    for _ in range(3):
        app.processEvents(); QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete); gc.collect()
settle(); base = rss(); print(f"base {base:.2f} GB", flush=True)
tree = win.tree_widget
for gi in range(tree.topLevelItemCount()):
    g = tree.topLevelItem(gi)
    for ti in range(g.childCount()):
        item = g.child(ti); name = item.text(0)
        if name in SKIP: continue
        win.open_tool(item, None); settle(); opened = rss()
        for s in win.mdi_area.subWindowList()[1:]: s.close()
        settle(); after = rss()
        print(f"{name:28s} open {opened:.2f} GB  after close {after:.2f} GB  kept {after - base:+.2f}", flush=True)
os._exit(0)
