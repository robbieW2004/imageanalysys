import os, sys, time, traceback, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox, QFileDialog, QInputDialog
app = QApplication([]); app.setApplicationName("Sherloq"); app.setApplicationVersion("test")
errors = []
sys.excepthook = lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb)))
for name in ("critical", "warning", "information", "question"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QInputDialog.getText = staticmethod(lambda *a, **k: ("", False))
import gui.sherloq_app.main as M
from gui.sherloq_app.core.utility import load_image
import skimage.data as d
fn = sys.argv[2] if len(sys.argv) > 2 else os.path.join(sys.argv[1], "astronaut.jpg")
if len(sys.argv) <= 2:
    cv.imwrite(fn, cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 90])
SKIP_TOOLS = {"TruFor", "Similarity Search", "Calibrated Scores", "Blind Spots", "PRNU Identification"}  # need models, folders or minutes
WORDS = ("calculate", "process", "compute", "analy", "run", "start", "estimate", "detect", "decode", "test")
win = M.MainWindow()
f, b, img = load_image(win, fn); win.initialize(f, b, img)
tree = win.tree_widget
pressed = []
for gi in range(tree.topLevelItemCount()):
    g = tree.topLevelItem(gi)
    for ti in range(g.childCount()):
        item = g.child(ti)
        name = item.text(0)
        before = len(errors)
        try:
            win.open_tool(item, None); app.processEvents()
            if name not in SKIP_TOOLS:
                sub = win.mdi_area.currentSubWindow()
                w = sub.widget() if sub else None
                for btn in (w.findChildren(QPushButton) if w else []):
                    t = btn.text().lower()
                    pass  # print("BTN", name, "|", btn.text(), "| enabled" if btn.isEnabled() else "| disabled")
                    if btn.isEnabled() and "..." not in t and any(k in t for k in WORDS):
                        btn.click()
                        pressed.append(f"{name}:{btn.text()}")
                        end = time.time() + 60
                        while time.time() < end:
                            app.processEvents(); time.sleep(0.05)
                            if btn.isEnabled() or len(errors) > before:
                                break
        except Exception:
            errors.append(f"{name}: " + traceback.format_exc())
        if len(errors) > before:
            print("FAIL", name); print(errors[-1][-900:])
for gi2 in []: pass
print("pressed", len(pressed), ":", ", ".join(pressed))
from PySide6.QtCore import QThread
end = time.time() + 300
while time.time() < end:
    running = [t for t in win.findChildren(QThread) if t.isRunning()]
    if not running:
        break
    app.processEvents(); time.sleep(0.1)
print("threads still running:", len([t for t in win.findChildren(QThread) if t.isRunning()]))
print("errors:", len(errors))
sys.stdout.flush()
os._exit(1 if errors else 0)
