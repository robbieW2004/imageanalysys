"""Open every tool of the tool tree and every entry of the Hide menu on one
photo and check that none raises. Tools that load web pages (Hex Editor,
Similarity Search) are skipped so the test needs no network."""

import os
import sys
import traceback

import cv2 as cv
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")

NO_WINDOW = {"Original Image"}  # shown in the main view, not as a tool window


def _photo(path):
    rng = np.random.default_rng(0)
    base = cv.resize(rng.random((24, 32, 3)).astype(np.float32), (640, 480), interpolation=cv.INTER_CUBIC)
    img = np.clip(cv.GaussianBlur(base, (0, 0), 3) * 200 + 25 + rng.normal(0, 3, (480, 640, 3)), 0, 255).astype(np.uint8)
    cv.putText(img, "Sherloq 2026", (40, 240), cv.FONT_HERSHEY_SIMPLEX, 2, (240, 240, 240), 4)
    cv.imwrite(str(path), img, [cv.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


@pytest.mark.skipif(os.environ.get("SHERLOQ_SKIP_SMOKE") == "1", reason="SHERLOQ_SKIP_SMOKE=1")
def test_every_tool_opens(tmp_path, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb))))
    import gui.sherloq_app.main as M
    from gui.sherloq_app.core.utility import load_image
    from gui.sherloq_app.ui import registry
    from gui.sherloq_app.ui.tools import wait_for_workers

    win = M.MainWindow()
    f, b, img = load_image(win, _photo(tmp_path / "photo.jpg"))
    win.initialize(f, b, img)
    tree = win.tree_widget
    failed, missing, opened = [], [], 0
    for gi in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(gi)
        for ti in range(group.childCount()):
            item = group.child(ti)
            name = item.text(0)
            if registry.find(name).network or name in NO_WINDOW:
                continue
            before, windows = len(errors), len(win.mdi_area.subWindowList())
            try:
                win.open_tool(item, None)
                app.processEvents()
            except Exception:  # noqa: BLE001
                errors.append(traceback.format_exc())
            if len(errors) > before:
                failed.append(f"{name}: {errors[-1][-600:]}")
            elif len(win.mdi_area.subWindowList()) > windows:
                opened += 1
            else:
                missing.append(name)
    win.mdi_area.closeAllSubWindows()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    actions = win.hide_menu.actions()
    for a in actions:
        a.trigger()
        app.processEvents()
    hide_opened = len(win.mdi_area.subWindowList())
    win.mdi_area.closeAllSubWindows()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert wait_for_workers(120000)
    app.processEvents()
    win.deleteLater()
    # destroy closed windows now: a web view still alive when Python exits
    # crashes Qt WebEngine's teardown (segmentation fault after the last test)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert not failed, "\n\n".join(failed)
    assert not missing, f"no window: {missing}"
    assert opened == sum(1 for t in registry.TOOLS if not t.network and t.name not in NO_WINDOW)
    assert hide_opened == len(actions) and not errors
