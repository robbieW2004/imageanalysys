from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from gui.sherloq_app import optional
from gui.sherloq_app.core.utility import modify_font
from gui.sherloq_app.ui import registry, reliability
from gui.sherloq_app.ui.icons import themed_icon


_RUNNING: set = set()


def keep_alive(thread):
    """Hold a reference to a running QThread until it finishes.

    A tool window can be closed while its worker still runs; if the last
    Python reference goes with the window, Qt destroys a running thread and
    aborts the whole program."""
    _RUNNING.add(thread)
    thread.finished.connect(lambda t=thread: _RUNNING.discard(t))
    return thread


def wait_for_workers(timeout_ms: int = 20000) -> bool:
    """Ask running workers to stop and wait for them; False if some are still running."""
    for t in list(_RUNNING):
        t.requestInterruption()
    ok = True
    for t in list(_RUNNING):
        if t.isRunning() and not t.wait(timeout_ms):
            ok = False
    return ok


class ToolWidget(QWidget):
    info_message = Signal(str)

    def __init__(self, parent=None):
        super(ToolWidget, self).__init__(parent)


def disable_if_missing(item, detector):
    """Grey out and uncheck a detector list item whose optional modules are missing."""
    lacking = optional.missing(detector.needs)
    if lacking:
        item.setCheckState(Qt.Unchecked)
        item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
        item.setToolTip(f"{', '.join(lacking)} is not installed. Install with:\n{optional.install_hint(lacking)}")
    return not lacking


class MissingDependencyWidget(ToolWidget):
    """Shown in place of a tool whose optional modules are not installed."""

    def __init__(self, tool, modules, parent=None):
        super().__init__(parent)
        self.modules = list(modules)
        label = QLabel(
            f"{tool} needs {', '.join(self.modules)}, which is not installed.\n\n"
            f"Install it with:\n{optional.install_hint(self.modules)}\n\n"
            "then restart Sherloq."
        )
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
        layout.addStretch()


_KIND_ICONS: dict = {}


def kind_icon(kind):
    """A coloured dot for a reliability kind (ui/reliability.py)."""
    if kind not in _KIND_ICONS:
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(reliability.KINDS[kind][2]))
        painter.drawEllipse(4, 4, 8, 8)
        painter.end()
        _KIND_ICONS[kind] = QIcon(pixmap)
    return _KIND_ICONS[kind]


class ToolTree(QTreeWidget):
    """Tool tree built from ui/registry.py; each item stores its ToolSpec name."""

    def __init__(self, parent=None):
        super(ToolTree, self).__init__(parent)
        for i, group in enumerate(registry.GROUPS):
            group_item = QTreeWidgetItem()
            group_item.setText(0, self.tr(f"[{group}]"))
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            group_item.setData(0, Qt.UserRole, False)
            group_item.setIcon(0, themed_icon(f"{i}.svg"))
            for j, spec in enumerate(registry.group_tools(group)):
                tool_item = QTreeWidgetItem(group_item)
                tool_item.setText(0, self.tr(spec.name))
                tool_item.setData(0, Qt.UserRole, True)
                tool_item.setData(0, Qt.UserRole + 1, i)
                tool_item.setData(0, Qt.UserRole + 2, j)
                tool_item.setData(0, Qt.UserRole + 3, spec.name)
                label, text = reliability.describe(spec.name)
                tool_item.setToolTip(0, f"{self.tr(spec.info)}\n\n{label}: {text}")
                tool_item.setIcon(0, kind_icon(reliability.get(spec.name).kind))
                if spec.progress == 0:
                    modify_font(tool_item, italic=True)
            self.addTopLevelItem(group_item)
        self.expandAll()
        self.setColumnCount(1)
        self.header().setVisible(False)
        self.setMaximumWidth(300)
        self.version = registry.version()

    def set_bold(self, tool, enabled):
        items = self.findItems(tool, Qt.MatchFixedString | Qt.MatchRecursive)
        if items:
            modify_font(items[0], bold=enabled)
