"""The tool registry is the single source for the tree, the loader and the Hide menu."""

import importlib
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui.sherloq_app.ui import registry  # noqa: E402


def test_specs_are_consistent():
    names = [t.name for t in registry.TOOLS]
    assert len(names) == len(set(names)), "tool names must be unique (they are window titles)"
    assert len(set(registry.GROUPS)) == len(registry.GROUPS)
    assert registry.HIDING in registry.GROUPS
    for t in registry.TOOLS:
        assert t.group in registry.GROUPS, t.name
        assert t.info, t.name
        assert t.progress in (0, 1, 2, 3), t.name
        assert set(t.inputs) <= {"filename", "image"}, t.name
    # groups appear as contiguous blocks in GROUPS order, so tree order equals list order
    order = [registry.GROUPS.index(t.group) for t in registry.TOOLS]
    assert order == sorted(order)
    assert all(registry.group_tools(g) for g in registry.GROUPS)


@pytest.mark.parametrize("spec", registry.TOOLS, ids=lambda t: t.name)
def test_spec_imports(spec):
    from gui.sherloq_app.ui.tools import ToolWidget

    module = importlib.import_module(spec.module)
    cls = getattr(module, spec.cls)
    assert issubclass(cls, ToolWidget)


def test_tree_and_menu_follow_registry():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from gui.sherloq_app.main import MainWindow

    win = MainWindow()
    tree = win.tree_widget
    assert tree.topLevelItemCount() == len(registry.GROUPS)
    seen = []
    for i, group in enumerate(registry.GROUPS):
        item = tree.topLevelItem(i)
        assert item.text(0) == f"[{group}]"
        for j in range(item.childCount()):
            child = item.child(j)
            assert child.data(0, Qt.UserRole + 3) == child.text(0)
            seen.append(child.text(0))
    assert seen == [t.name for t in registry.TOOLS]
    assert [a.text() for a in win.hide_menu.actions()] == [
        t.name for t in registry.group_tools(registry.HIDING)
    ]
    assert tree.version == "2.67f"
    win.deleteLater()


def test_missing_optional_module_opens_install_hint(monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtWidgets import QApplication, QLabel

    app = QApplication.instance() or QApplication([])
    from gui.sherloq_app import optional
    from gui.sherloq_app.main import MainWindow
    from gui.sherloq_app.ui.tools import MissingDependencyWidget

    monkeypatch.setattr(optional, "missing", lambda modules: [m for m in modules if m == "torch"])
    win = MainWindow()
    win.tree_widget.setEnabled(True)
    item = win.tree_widget.findItems("Composite Splicing", Qt.MatchFixedString | Qt.MatchRecursive)[0]
    win.open_tool(item, None)
    (sub,) = win.mdi_area.subWindowList()
    widget = sub.widget()
    assert isinstance(widget, MissingDependencyWidget) and widget.modules == ["torch"]
    text = widget.findChild(QLabel).text()
    assert "pip install torch" in text and ".[noiseprint]" in text
    win.mdi_area.closeAllSubWindows()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()

