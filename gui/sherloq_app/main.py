import importlib
import os
import sys

from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QKeySequence, QAction
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QMdiArea,
    QMdiSubWindow,
    QDockWidget,
    QMessageBox,
)

from gui.sherloq_app.ui.icons import themed_icon
from gui.sherloq_app import optional
from gui.sherloq_app.ui import registry, reliability
from gui.sherloq_app.ui.tools import MissingDependencyWidget, ToolTree, wait_for_workers
from gui.sherloq_app.core.utility import modify_font, load_image

HIDING_GROUP = registry.GROUPS.index(registry.HIDING)


class MainWindow(QMainWindow):
    max_recent = 5

    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        QApplication.setApplicationName("Sherloq")
        QApplication.setOrganizationName("Guido Bartoli")
        QApplication.setOrganizationDomain("http://www.guidobartoli.com")
        QApplication.setApplicationVersion(ToolTree().version)
        QApplication.setWindowIcon(themed_icon("sherloq_white.png"))
        self.setWindowTitle(
            f"{QApplication.applicationName()} {QApplication.applicationVersion()}"
        )
        self.mdi_area = QMdiArea()
        self.setCentralWidget(self.mdi_area)
        self.filename = None
        self.image = None
        modify_font(self.statusBar(), bold=True)

        tree_dock = QDockWidget(self.tr("TOOLS"), self)
        tree_dock.setObjectName("tree_dock")
        tree_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.LeftDockWidgetArea, tree_dock)
        self.tree_widget = ToolTree()
        self.tree_widget.setObjectName("tree_widget")
        self.tree_widget.itemDoubleClicked.connect(self.open_tool)
        tree_dock.setWidget(self.tree_widget)

        tools_action = tree_dock.toggleViewAction()
        tools_action.setText(self.tr("Show tools"))
        tools_action.setToolTip(self.tr("Toggle toolset visibility"))
        tools_action.setShortcut(QKeySequence(Qt.Key_Tab))
        tools_action.setObjectName("tools_action")
        tools_action.setIcon(themed_icon("tools.svg"))

        help_action = QAction(self.tr("Show help"), self)
        help_action.setToolTip(self.tr("Toggle online help"))
        help_action.setShortcut(QKeySequence.HelpContents)
        help_action.setObjectName("help_action")
        help_action.setIcon(themed_icon("help.svg"))
        help_action.setCheckable(True)
        help_action.setEnabled(False)

        load_action = QAction(self.tr("&Load image..."), self)
        load_action.setToolTip(self.tr("Load an image to analyze"))
        load_action.setShortcut(QKeySequence.Open)
        load_action.triggered.connect(self.load_file)
        load_action.setObjectName("load_action")
        load_action.setIcon(themed_icon("load.svg"))

        quit_action = QAction(self.tr("&Quit"), self)
        quit_action.setToolTip(self.tr("Exit from Sherloq"))
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        quit_action.setObjectName("quit_action")
        quit_action.setIcon(themed_icon("quit.svg"))

        tabbed_action = QAction(self.tr("&Tabbed"), self)
        tabbed_action.setToolTip(self.tr("Toggle tabbed view for window area"))
        tabbed_action.setShortcut(QKeySequence(Qt.Key_F10))
        tabbed_action.setCheckable(True)
        tabbed_action.triggered.connect(self.toggle_view)
        tabbed_action.setObjectName("tabbed_action")
        tabbed_action.setIcon(themed_icon("tabbed.svg"))

        prev_action = QAction(self.tr("&Previous"), self)
        prev_action.setToolTip(self.tr("Select the previous tool window"))
        prev_action.setShortcut(QKeySequence.PreviousChild)
        prev_action.triggered.connect(self.mdi_area.activatePreviousSubWindow)
        prev_action.setObjectName("prev_action")
        prev_action.setIcon(themed_icon("previous.svg"))

        next_action = QAction(self.tr("&Next"), self)
        next_action.setToolTip(self.tr("Select the next tool window"))
        next_action.setShortcut(QKeySequence.NextChild)
        next_action.triggered.connect(self.mdi_area.activateNextSubWindow)
        next_action.setObjectName("next_action")
        next_action.setIcon(themed_icon("next.svg"))

        tile_action = QAction(self.tr("&Tile"), self)
        tile_action.setToolTip(self.tr("Arrange windows into non-overlapping views"))
        tile_action.setShortcut(QKeySequence(Qt.Key_F11))
        tile_action.triggered.connect(self.mdi_area.tileSubWindows)
        tile_action.setObjectName("tile_action")
        tile_action.setIcon(themed_icon("tile.svg"))

        cascade_action = QAction(self.tr("&Cascade"), self)
        cascade_action.setToolTip(self.tr("Arrange windows into overlapping views"))
        cascade_action.setShortcut(QKeySequence(Qt.Key_F12))
        cascade_action.triggered.connect(self.mdi_area.cascadeSubWindows)
        cascade_action.setObjectName("cascade_action")
        cascade_action.setIcon(themed_icon("cascade.svg"))

        close_action = QAction(self.tr("Close &All"), self)
        close_action.setToolTip(self.tr("Close all open tool windows"))
        close_action.setShortcut(QKeySequence(Qt.CTRL | Qt.SHIFT | Qt.Key_W))
        close_action.triggered.connect(self.mdi_area.closeAllSubWindows)
        close_action.setObjectName("close_action")
        close_action.setIcon(themed_icon("close.svg"))

        self.full_action = QAction(self.tr("Full screen"), self)
        self.full_action.setToolTip(self.tr("Switch to full screen mode"))
        self.full_action.setShortcut(QKeySequence.FullScreen)
        self.full_action.triggered.connect(self.change_view)
        self.full_action.setObjectName("full_action")
        self.full_action.setIcon(themed_icon("full.svg"))

        self.normal_action = QAction(self.tr("Normal view"), self)
        self.normal_action.setToolTip(self.tr("Back to normal view mode"))
        self.normal_action.setShortcut(QKeySequence(Qt.CTRL | Qt.Key_F12))
        self.normal_action.triggered.connect(self.change_view)
        self.normal_action.setObjectName("normal_action")
        self.normal_action.setIcon(themed_icon("normal.svg"))

        about_action = QAction(self.tr("&About..."), self)
        about_action.setToolTip(self.tr("Information about this program"))
        about_action.triggered.connect(self.show_about)
        about_action.setObjectName("about_action")
        about_action.setIcon(themed_icon("sherloq_alpha.png"))

        reliability_action = QAction(self.tr("&Reliability Labels..."), self)
        reliability_action.setToolTip(self.tr("What the coloured markers in the tool tree mean"))
        reliability_action.triggered.connect(self.show_reliability)
        reliability_action.setObjectName("reliability_action")

        about_qt_action = QAction(self.tr("About &Qt"), self)
        about_qt_action.setToolTip(self.tr("Information about the Qt Framework"))
        about_qt_action.triggered.connect(QApplication.aboutQt)
        about_qt_action.setIcon(themed_icon("Qt.svg"))

        file_menu = self.menuBar().addMenu(self.tr("&File"))
        file_menu.addAction(load_action)
        file_menu.addSeparator()
        self.recent_actions = [None] * self.max_recent
        for i in range(len(self.recent_actions)):
            self.recent_actions[i] = QAction(self)
            self.recent_actions[i].setVisible(False)
            self.recent_actions[i].triggered.connect(self.open_recent)
            file_menu.addAction(self.recent_actions[i])
        file_menu.addSeparator()
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu(self.tr("&View"))
        view_menu.addAction(tools_action)
        view_menu.addAction(help_action)
        view_menu.addSeparator()
        view_menu.addAction(self.full_action)
        view_menu.addAction(self.normal_action)

        window_menu = self.menuBar().addMenu(self.tr("&Window"))
        window_menu.addAction(prev_action)
        window_menu.addAction(next_action)
        window_menu.addSeparator()
        window_menu.addAction(tile_action)
        window_menu.addAction(cascade_action)
        window_menu.addAction(tabbed_action)
        window_menu.addSeparator()
        window_menu.addAction(close_action)

        # the Hiding group again as a menu: tools that hide data in the loaded image
        self.hide_menu = self.menuBar().addMenu(self.tr("H&ide"))
        hiding = self.tree_widget.topLevelItem(HIDING_GROUP)
        for j in range(hiding.childCount()):
            item = hiding.child(j)
            action = QAction(item.text(0), self)
            action.setToolTip(item.toolTip(0))
            action.setStatusTip(item.toolTip(0))
            action.triggered.connect(lambda _=False, it=item: self.open_tool(it, None))
            self.hide_menu.addAction(action)
        self.hide_menu.setEnabled(False)

        help_menu = self.menuBar().addMenu(self.tr("&Help"))
        help_menu.addAction(help_action)
        help_menu.addSeparator()
        help_menu.addAction(about_action)
        help_menu.addAction(about_qt_action)
        help_menu.addSeparator()
        help_menu.addAction(reliability_action)

        main_toolbar = self.addToolBar(self.tr("&Toolbar"))
        main_toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        main_toolbar.addAction(load_action)
        main_toolbar.addSeparator()
        main_toolbar.addAction(tools_action)
        main_toolbar.addAction(help_action)
        main_toolbar.addSeparator()
        main_toolbar.addAction(prev_action)
        main_toolbar.addAction(next_action)
        main_toolbar.addSeparator()
        main_toolbar.addAction(tile_action)
        main_toolbar.addAction(cascade_action)
        main_toolbar.addAction(tabbed_action)
        main_toolbar.addAction(close_action)
        # main_toolbar.addSeparator()
        # main_toolbar.addAction(self.normal_action)
        # main_toolbar.addAction(self.full_action)
        main_toolbar.setAllowedAreas(Qt.TopToolBarArea | Qt.BottomToolBarArea)
        main_toolbar.setObjectName("main_toolbar")

        settings = QSettings()
        settings.beginGroup("main_window")
        self.restoreGeometry(settings.value("geometry"))
        self.restoreState(settings.value("state"))
        self.recent_files = settings.value("recent_files")
        if self.recent_files is None:
            self.recent_files = []
        elif not isinstance(self.recent_files, list):
            self.recent_files = [self.recent_files]
        self.update_recent()
        settings.endGroup()

        prev_action.setEnabled(False)
        next_action.setEnabled(False)
        tile_action.setEnabled(False)
        cascade_action.setEnabled(False)
        close_action.setEnabled(False)
        tabbed_action.setEnabled(False)
        self.tree_widget.setEnabled(False)
        self.showNormal()
        self.normal_action.setEnabled(False)
        self.show_message(self.tr("Ready"))

    def change_view(self):
        if self.isFullScreen():
            self.showNormal()
            self.showMaximized()
            self.full_action.setEnabled(True)
            self.normal_action.setEnabled(False)
        else:
            self.showFullScreen()
            self.full_action.setEnabled(False)
            self.normal_action.setEnabled(True)

    def closeEvent(self, event):
        settings = QSettings()
        settings.beginGroup("main_window")
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("state", self.saveState())
        settings.setValue("recent_files", self.recent_files)
        settings.endGroup()
        settings.sync()
        super(MainWindow, self).closeEvent(event)
        if not wait_for_workers():
            # a long analysis ignored the stop request: leave without Qt's
            # abort on destroying a running thread
            os._exit(0)

    def update_recent(self):
        if not self.recent_files:
            return
        self.recent_files = [f for f in self.recent_files if os.path.isfile(f)]
        for i in range(len(self.recent_actions)):
            if i < len(self.recent_files):
                text = f"&{i + 1} {os.path.basename(self.recent_files[i])}"
                self.recent_actions[i].setText(text)
                self.recent_actions[i].setData(self.recent_files[i])
                self.recent_actions[i].setVisible(True)
            else:
                self.recent_actions[i].setVisible(False)

    def open_recent(self):
        action = self.sender()
        if action:
            filename, basename, image = load_image(self, action.data())
            self.initialize(filename, basename, image)

    def initialize(self, filename, basename, image):
        self.filename = filename
        self.image = image
        self.findChild(ToolTree, "tree_widget").setEnabled(True)
        self.findChild(QAction, "prev_action").setEnabled(True)
        self.findChild(QAction, "next_action").setEnabled(True)
        self.findChild(QAction, "tile_action").setEnabled(True)
        self.findChild(QAction, "cascade_action").setEnabled(True)
        self.findChild(QAction, "close_action").setEnabled(True)
        self.findChild(QAction, "tabbed_action").setEnabled(True)
        self.hide_menu.setEnabled(True)
        self.setWindowTitle(
            f"({basename}) - {QApplication.applicationName()} {QApplication.applicationVersion()}"
        )
        if filename not in self.recent_files:
            self.recent_files.insert(0, filename)
            if len(self.recent_files) > self.max_recent:
                self.recent_files = self.recent_files[: self.max_recent]
            self.update_recent()
        self.show_message(self.tr(f'Image "{basename}" successfully loaded'))

        # FIXME: disable_bold della chiusura viene chiamato DOPO open_tool e nell'albero la voce NON diventa neretto
        self.mdi_area.closeAllSubWindows()
        self.open_tool(self.tree_widget.topLevelItem(0).child(0), None)

    def load_file(self):
        filename, basename, image = load_image(self)
        if filename is None:
            return
        self.initialize(filename, basename, image)

    def open_tool(self, item, _):
        if not item.data(0, Qt.UserRole):
            return
        group = item.data(0, Qt.UserRole + 1)
        for sub_window in self.mdi_area.subWindowList():
            if sub_window.windowTitle() == item.text(0):
                sub_window.setFocus()
                return

        try:
            spec = registry.find(item.data(0, Qt.UserRole + 3))
            if spec is None:
                return
            lacking = optional.missing(spec.needs)
            if lacking:
                tool_widget = MissingDependencyWidget(spec.name, lacking)
            else:
                widget_class = getattr(importlib.import_module(spec.module), spec.cls)
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    tool_widget = widget_class(*(getattr(self, a) for a in spec.inputs))
                finally:
                    QApplication.restoreOverrideCursor()
        except ModuleNotFoundError as e:  # a dependency missing from the environment
            tool_widget = MissingDependencyWidget(item.text(0), [e.name or str(e)])
        except Exception as e:  # a missing or broken native library must not take Sherloq down
            QMessageBox.critical(
                self,
                self.tr("Tool unavailable"),
                self.tr("Could not open {}:\n{}: {}").format(item.text(0), type(e).__name__, e),
            )
            return
        tool_widget.info_message.connect(self.show_message)
        label, text = reliability.describe(item.text(0))
        self.show_message(f"{item.text(0)}: {label}. {text}")

        sub_window = QMdiSubWindow()
        sub_window.setWidget(tool_widget)
        sub_window.setWindowTitle(item.text(0))
        sub_window.setObjectName(item.text(0))
        sub_window.setAttribute(Qt.WA_DeleteOnClose)
        sub_window.setWindowIcon(themed_icon(f"{group}.svg"))
        self.mdi_area.addSubWindow(sub_window)
        sub_window.show()
        sub_window.destroyed.connect(self.disable_bold)
        self.tree_widget.set_bold(item.text(0), enabled=True)

    def disable_bold(self, item):
        self.tree_widget.set_bold(item.windowTitle(), enabled=False)

    def toggle_view(self, tabbed):
        if tabbed:
            self.mdi_area.setViewMode(QMdiArea.TabbedView)
            self.mdi_area.setTabsClosable(True)
            self.mdi_area.setTabsMovable(True)
        else:
            self.mdi_area.setViewMode(QMdiArea.SubWindowView)
        self.findChild(QAction, "tile_action").setEnabled(not tabbed)
        self.findChild(QAction, "cascade_action").setEnabled(not tabbed)

    def show_about(self):
        message = f"<h2>{QApplication.applicationName()} {QApplication.applicationVersion()}</h2>"
        message += "<h3>A digital image forensic toolkit</h3>"
        message += f'<p>author: <a href="{QApplication.organizationDomain()}">{QApplication.organizationName()}</a></p>'
        message += '<p>source: <a href="https://github.com/GuidoBartoli/sherloq">GitHub repository</a></p>'
        message += '<p>license: <a href="https://www.gnu.org/licenses/gpl-3.0.html">GNU GPLv3</a></p>'
        message += '<p>libraries: <a href="https://opencv.org/">OpenCV</a> <a href="https://exiftool.org/">ExifTool</a> <a href="https://pytorch.org/">PyTorch</a></p>'
        QMessageBox.about(self, self.tr("About"), message)

    def show_reliability(self):
        rows = "".join(
            f'<tr><td><span style="color:{colour}">&#9679;</span> <b>{label}</b></td><td>{meaning}</td></tr>'
            for label, meaning, colour in reliability.KINDS.values()
        )
        message = (
            "<p>The dot before each tool says what kind of evidence it gives. "
            "Its tooltip and the status bar show the measured numbers.</p>"
            f"<table cellspacing=6>{rows}</table>"
            "<p>Sources: docs/capabilities.md and eval/INDEX.md.</p>"
        )
        QMessageBox.information(self, self.tr("Reliability Labels"), message)

    def show_message(self, message):
        self.statusBar().showMessage(message, 10000)


def main():
    application = QApplication(sys.argv)
    _window = MainWindow()  # a reference keeps the window alive while the loop runs
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
