"""Encoder Signature: which software wrote this JPEG last?

Shows the encoder choices found in the file's marker structure with what they
usually mean, and ranks a user built library of reference signatures by
agreement. The parsing and matching live in ``gui.sherloq_app.core.encoder``.
"""

from __future__ import annotations

import html
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from gui.sherloq_app.core import encoder as E
from gui.sherloq_app.ui.tools import ToolWidget


class EncoderWidget(ToolWidget):
    def __init__(self, filename, parent=None, library_path=None):
        super().__init__(parent)
        self.filename = filename
        self.library_path = library_path or E.default_library_path()
        self.sig = None
        self.segments = []

        self.report = QTextBrowser()
        self.segment_table = QTableWidget(0, 3)
        self.segment_table.setHorizontalHeaderLabels(["Offset", "Length", "Segment"])
        self.segment_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.segment_table.horizontalHeader().setStretchLastSection(True)
        self.segment_table.verticalHeader().setVisible(False)
        self.segment_table.setEditTriggers(QTableWidget.NoEditTriggers)

        lib_box = QGroupBox("Reference library")
        self.match_table = QTableWidget(0, 3)
        self.match_table.setHorizontalHeaderLabels(["Reference", "Agreement", "Differs in"])
        self.match_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.match_table.horizontalHeader().setStretchLastSection(True)
        self.match_table.verticalHeader().setVisible(False)
        self.match_table.setEditTriggers(QTableWidget.NoEditTriggers)
        add_this = QPushButton("Add This File...")
        add_this.setToolTip("Store this file's signature under a label, e.g. when its origin is known.")
        add_this.clicked.connect(self._add_this)
        add_files = QPushButton("Add Reference Files...")
        add_files.setToolTip("JPEGs of known origin: your phone's photos, files downloaded back from a platform...")
        add_files.clicked.connect(self._add_files)
        self.lib_label = QLabel()
        self.lib_label.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(add_this)
        row.addWidget(add_files)
        ll = QVBoxLayout(lib_box)
        ll.addWidget(self.match_table)
        ll.addLayout(row)
        ll.addWidget(self.lib_label)

        left = QVBoxLayout()
        left.addWidget(self.report, 3)
        left.addWidget(self.segment_table, 2)
        main = QHBoxLayout(self)
        main.addLayout(left, 3)
        main.addWidget(lib_box, 2)
        self.analyse()

    def analyse(self):
        try:
            self.sig, self.segments = E.read(self.filename)
        except (OSError, ValueError) as e:
            self.report.setHtml(f"<p>Not a readable JPEG file: {html.escape(str(e))}</p>")
            self.sig = None
            self._refresh_library()
            return
        sig = self.sig
        head = (
            f"<h3>{html.escape(os.path.basename(self.filename))}</h3>"
            f"<p>{sig.width}x{sig.height}, {sig.coding or 'unknown coding'}, {sig.components} component(s), "
            f"signature <code>{sig.key()}</code></p>"
        )
        items = "".join(
            f"<li><b>{html.escape(o.text)}</b><br>{html.escape(o.meaning)}</li>" for o in E.describe(sig)
        )
        self.report.setHtml(head + f"<ul>{items}</ul>")
        self.segment_table.setRowCount(len(self.segments))
        for r, seg in enumerate(self.segments):
            for c, text in enumerate([str(seg.offset), str(seg.length), seg.label]):
                self.segment_table.setItem(r, c, QTableWidgetItem(text))
        self._refresh_library()

    def _refresh_library(self):
        refs = E.load_library(self.library_path)
        self.lib_label.setText(f"{len(refs)} reference(s) in {html.escape(self.library_path)}")
        if self.sig is None:
            self.match_table.setRowCount(0)
            return
        matches = E.match(self.sig, refs)
        self.match_table.setRowCount(len(matches))
        for r, m in enumerate(matches):
            cells = [m.label + (f" ({m.source})" if m.source else ""), f"{100 * m.score:.0f}%", ", ".join(m.different)]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if m.score == 1.0:
                    item.setForeground(QBrush(QColor(0, 150, 0)))
                self.match_table.setItem(r, c, item)
        if matches and matches[0].score == 1.0:
            self.info_message.emit(f"Encoder signature matches '{matches[0].label}'")

    def _ask_label(self, default=""):
        label, ok = QInputDialog.getText(self, "Reference Label", "Where do these files come from?", text=default)
        return label.strip() if ok and label.strip() else None

    def _add_this(self):
        if self.sig is None:
            return
        label = self._ask_label()
        if label:
            E.add_reference(label, self.filename, self.library_path)
            self._refresh_library()

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Reference JPEGs", "", "JPEG (*.jpg *.jpeg)")
        if not paths:
            return
        label = self._ask_label()
        if not label:
            return
        failed = []
        for p in paths:
            try:
                E.add_reference(label, p, self.library_path)
            except (OSError, ValueError):
                failed.append(os.path.basename(p))
        self._refresh_library()
        if failed:
            self.lib_label.setText(self.lib_label.text() + f"<br>Skipped (not JPEG): {html.escape(', '.join(failed))}")
            self.lib_label.setTextFormat(Qt.RichText)
