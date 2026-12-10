"""Device Identifiers: serial numbers, counters, owners and document IDs of
the picture, and the pictures of its folder that share them."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
)

from gui.sherloq_app.core import identifiers as ID
from gui.sherloq_app.core.utility import exiftool_exe
from gui.sherloq_app.tools.stego.common import esc
from gui.sherloq_app.ui.tools import ToolWidget


class IdentifiersWidget(ToolWidget):
    def __init__(self, filename, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([self.tr("Kind"), self.tr("Tag"), self.tr("Value")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.folder_button = QPushButton(self.tr("Link with the pictures in this folder"))
        self.report = QTextEdit()
        self.report.setReadOnly(True)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.report)
        row = QHBoxLayout()
        row.addWidget(self.folder_button)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addLayout(row)
        layout.addWidget(split, 1)
        self.folder_button.clicked.connect(self.link_folder)

        exe = exiftool_exe()
        if not filename or not os.path.exists(filename):
            self.summary.setText("<b>No file to analyse</b> (the image was not loaded from a file).")
            self.folder_button.setEnabled(False)
            return
        if not exe:
            self.summary.setText("<b>ExifTool was not found</b>: install it to read serial numbers and counters.")
            self.folder_button.setEnabled(False)
            return
        self.record = ID.analyse_file(filename, exe)
        self.fill()

    def fill(self):
        ids = self.record.idents
        serials = [i for i in ids if i.category in ("Camera body", "Lens") and "serial" in i.tag.lower()]
        if not ids:
            head = "<b>No identifiers</b>: the metadata names no device, owner, counter or document."
        else:
            head = f"<b>{len(ids)} identifiers</b>"
            if serials:
                head += f", including {len(serials)} serial number(s) that tie the picture to one camera or lens"
            head += ". Link the folder to find the other pictures that share them."
        self.summary.setText(head)
        self.table.setRowCount(len(ids))
        for r, i in enumerate(ids):
            for c, v in enumerate((i.category, i.tag, i.value)):
                cell = QTableWidgetItem(v)
                cell.setToolTip(v)
                self.table.setItem(r, c, cell)
        self.table.resizeColumnsToContents()
        self.info_message.emit(f"Device identifiers: {len(ids)}")

    def link_folder(self):
        folder = os.path.dirname(os.path.abspath(self.filename))
        records = ID.analyse_folder(folder, exiftool_exe())
        own = os.path.abspath(self.filename)
        mine = {(i.tag.split(":")[-1], i.value) for i in self.record.idents}
        lines = [f"<p><b>{len(records)} pictures and videos</b> in {esc(folder)}.</p>"]
        shared = [lk for lk in ID.links(records) if (lk.tag, lk.value) in mine]
        others = [lk for lk in ID.links(records) if (lk.tag, lk.value) not in mine]
        if shared:
            lines.append("<p><b>Shared with this picture:</b></p><ul>")
            for lk in shared:
                files = [os.path.basename(f) for f in lk.files if os.path.abspath(f) != own]
                lines.append(f"<li>{esc(lk.tag)} = {esc(lk.value)}: {esc(', '.join(files))}</li>")
            lines.append("</ul>")
        else:
            lines.append("<p>No other picture shares a serial number, owner or document ID with this one.</p>")
        if others:
            lines.append("<p><b>Other groups in the folder:</b></p><ul>")
            for lk in others[:40]:
                lines.append(f"<li>{esc(lk.tag)} = {esc(lk.value)}: {len(lk.files)} files</li>")
            lines.append("</ul>")
        problems = ID.counter_order(records)
        if problems:
            lines.append("<p><b>Counters and capture times disagree</b> (a camera's counters only go up: the clock "
                         "was changed, or a date was edited):</p><ul>")
            for p in problems[:40]:
                lines.append(
                    f"<li>{esc(p.device)}, {esc(p.counter)}: {esc(p.earlier[0])} has {p.earlier[1]} at {p.earlier[2]}, "
                    f"but {esc(p.later[0])} has {p.later[1]} at {p.later[2]}</li>"
                )
            lines.append("</ul>")
        else:
            lines.append("<p>Shutter and file counters follow the capture times for every camera body with two or "
                         "more pictures here.</p>")
        self.report.setHtml("".join(lines))
        self.info_message.emit(f"Linked {len(records)} files")
