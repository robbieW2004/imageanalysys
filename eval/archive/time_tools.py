import os, sys, time, traceback, numpy as np, cv2 as cv
os.environ["QT_QPA_PLATFORM"] = "offscreen"
t0 = time.perf_counter()
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox, QFileDialog
app = QApplication([]); app.setApplicationName("Sherloq"); app.setApplicationVersion("test")
for name in ("critical", "warning", "information", "question"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
from PySide6.QtCore import QThread
import gui.sherloq_app.main as M
from gui.sherloq_app.core.utility import load_image
win = M.MainWindow()
t1 = time.perf_counter()
f, b, img = load_image(win, sys.argv[1]); win.initialize(f, b, img); app.processEvents()
t2 = time.perf_counter()
print(f"startup {t1 - t0:.2f}s, load+initialize {t2 - t1:.2f}s, image {img.shape}", flush=True)
WORDS = ("calculate", "process", "compute", "estimate", "decode")
SKIP = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()
tree = win.tree_widget
rows = []
for gi in range(tree.topLevelItemCount()):
    g = tree.topLevelItem(gi)
    for ti in range(g.childCount()):
        item = g.child(ti); name = item.text(0)
        if name in SKIP:
            continue
        a = time.perf_counter()
        win.open_tool(item, None); app.processEvents()
        # wait for background workers
        while any(t.isRunning() for t in win.findChildren(QThread)) or any(t.isRunning() for t in __import__("gui.sherloq_app.ui.tools", fromlist=["x"])._RUNNING):
            app.processEvents(); time.sleep(0.02)
            if time.perf_counter() - a > 240: break
        opened = time.perf_counter() - a
        proc = 0.0
        sub = win.mdi_area.currentSubWindow()
        w = sub.widget() if sub else None
        for btn in (w.findChildren(QPushButton) if w else []):
            if btn.isEnabled() and "..." not in btn.text() and any(k in btn.text().lower() for k in WORDS):
                c = time.perf_counter(); btn.click(); app.processEvents()
                # synchronous tools are done when click() returns; threaded ones when their workers stop
                RUN = __import__("gui.sherloq_app.ui.tools", fromlist=["x"])._RUNNING
                while (any(t.isRunning() for t in win.findChildren(QThread)) or any(t.isRunning() for t in RUN)) and time.perf_counter() - c < 240:
                    app.processEvents(); time.sleep(0.02)
                app.processEvents()
                proc += time.perf_counter() - c
        rows.append((opened + proc, opened, proc, name))
        import resource
        print(f"  tool {opened + proc:7.2f}s  {name}  peak so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
        for s in win.mdi_area.subWindowList()[1:]:
            s.close()
        from PySide6.QtCore import QEvent, QCoreApplication
        import gc
        for _ in range(3):
            app.processEvents(); QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete); gc.collect()
for total, o, p, n in sorted(rows, reverse=True):
    print(f"{total:7.2f}s  open {o:6.2f}  process {p:6.2f}  {n}")
os._exit(0)
