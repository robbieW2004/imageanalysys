import os, sys, traceback, numpy as np, cv2 as cv
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([]); app.setApplicationName("Sherloq"); app.setApplicationVersion("test")
errors = []
sys.excepthook = lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb)))
import gui.sherloq_app.main as M
from gui.sherloq_app.core.utility import load_image
import skimage.data as d
fn = os.path.join(sys.argv[1], "astronaut.jpg"); cv.imwrite(fn, cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 90])
if len(sys.argv) > 2: fn = sys.argv[2]
win = M.MainWindow()
f, b, img = load_image(win, fn); win.initialize(f, b, img)
tree = win.tree_widget
opened, skipped = [], []
for gi in range(tree.topLevelItemCount()):
    g = tree.topLevelItem(gi)
    for ti in range(g.childCount()):
        item = g.child(ti)
        n0 = len(win.mdi_area.subWindowList()); before = len(errors)
        try:
            win.open_tool(item, None); app.processEvents()
        except Exception:
            errors.append(f"{item.text(0)}: " + traceback.format_exc())
        if len(errors) > before:
            print("FAIL", item.text(0)); print(errors[-1][-800:])
        elif len(win.mdi_area.subWindowList()) > n0:
            opened.append(item.text(0))
        else:
            skipped.append(item.text(0))
print("opened", len(opened), ":", ", ".join(opened))
print("not implemented (no window):", ", ".join(skipped))
print("errors:", len(errors))
acts = win.hide_menu.actions(); n0 = len(win.mdi_area.subWindowList())
win.mdi_area.closeAllSubWindows(); app.processEvents()
for a in acts: a.trigger(); app.processEvents()
print("hide menu", win.hide_menu.isEnabled(), len(acts), "opened", len(win.mdi_area.subWindowList()), "errors", len(errors))
