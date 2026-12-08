"""Hidden Data: what the image file carries besides the image.

Walks the container (JPEG segments, PNG chunks, GIF blocks, RIFF chunks, BMP
layout) and reports data no decoder shows: appended files, unknown segments,
comments and text chunks, checksum mismatches, PNG rows beyond the declared
height, bytes between segments. Each finding with data can be saved."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from gui.sherloq_app.core import stego_file as SF
from gui.sherloq_app.tools.stego.common import esc, hexdump, save_bytes
from gui.sherloq_app.ui.tools import ToolWidget

COLORS = {SF.INFO: None, SF.NOTE: QColor(255, 200, 80, 90), SF.ALERT: QColor(255, 80, 80, 110)}


class HiddenDataWidget(ToolWidget):
    def __init__(self, filename, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([self.tr("Level"), self.tr("Finding"), self.tr("Offset"), self.tr("Bytes"), self.tr("Detail")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = self.details.font()
        font.setFamily("monospace")
        self.details.setFont(font)
        self.save_button = QPushButton(self.tr("Save selected data..."))
        self.save_button.setEnabled(False)

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.details)
        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(split)
        layout.addLayout(buttons)

        self.report = None
        self.table.itemSelectionChanged.connect(self.selected)
        self.save_button.clicked.connect(self.save)
        if not filename or not os.path.exists(filename):
            self.summary.setText("<b>No file to analyse</b> (the image was not loaded from a file).")
            return
        self.report = SF.analyse(filename)
        self.fill()

    def fill(self):
        r = self.report
        self.summary.setText(
            r.summary()
            + "<br><i>Select a finding to see its bytes; the structure and any text the file carries are listed below "
            "when nothing is selected.</i>"
        )
        order = sorted(range(len(r.findings)), key=lambda i: -r.findings[i].level)
        self.rows = [r.findings[i] for i in order]
        self.table.setRowCount(len(self.rows))
        for row, f in enumerate(self.rows):
            values = [SF.LEVEL[f.level], f.title, "" if f.offset is None else f"{f.offset:,}", f"{f.length:,}" if f.length else "", f.detail]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setToolTip(v)
                if COLORS[f.level] is not None:
                    item.setBackground(QBrush(COLORS[f.level]))
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self.show_overview()
        self.info_message.emit("Hidden data analysis done")

    def show_overview(self):
        r = self.report
        lines = [f"{r.format} file, {r.size:,} bytes", "", "Structure:"] + ["  " + s for s in r.structure]
        if r.texts:
            lines += ["", "Text in the file:"]
            for t in r.texts:
                lines.append(f"  [{t.where}] {t.key}: {t.text[:2000]}")
        self.details.setPlainText("\n".join(lines))

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.save_button.setEnabled(False)
            self.show_overview()
            return
        f = self.rows[rows[0].row()]
        self.save_button.setEnabled(f.length > 0)
        if f.length > 0:
            data = SF.carve(self.filename, f)
            self.details.setPlainText(f"{f.title}\n{f.detail}\n\n" + hexdump(data))
        else:
            self.details.setPlainText(f"{f.title}\n{f.detail}")

    def save(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        f = self.rows[rows[0].row()]
        base = os.path.splitext(os.path.basename(self.filename))[0]
        path = save_bytes(self, SF.carve(self.filename, f), f"{base}_{f.offset}.{f.ext}")
        if path:
            self.info_message.emit(f"Saved {f.length:,} bytes to {esc(path)}")
