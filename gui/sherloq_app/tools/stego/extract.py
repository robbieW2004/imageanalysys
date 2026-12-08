"""LSB Extraction: read a message out of the pixels' low bits.

Tries every common layout (bit planes, channel order, row or column order,
bit order) and lists those whose stream starts with a file signature or
readable text. Any layout can also be read by hand and saved."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from gui.sherloq_app.core import stego_extract as SE
from gui.sherloq_app.core.signatures import identify
from gui.sherloq_app.tools.stego.common import esc, hexdump, is_jpeg, save_bytes
from gui.sherloq_app.ui.tools import ToolWidget


class ExtractWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.planes = SE.load_planes(filename, image)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([self.tr("Layout"), self.tr("Content"), self.tr("Preview")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.dump = QPlainTextEdit()
        self.dump.setReadOnly(True)
        self.dump.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = self.dump.font()
        font.setFamily("monospace")
        self.dump.setFont(font)

        self.channel_combo = QComboBox()
        for lay in SE.layouts(self.planes):
            if self.channel_combo.findText(lay.channels) < 0:
                self.channel_combo.addItem(lay.channels)
        self.bits_combo = QComboBox()
        self.bits_combo.addItems(list(SE.BITS))
        self.order_combo = QComboBox()
        self.order_combo.addItems(["rows", "columns"])
        self.msb_check = QCheckBox(self.tr("MSB first"))
        self.msb_check.setChecked(True)
        self.read_button = QPushButton(self.tr("Read"))
        self.save_button = QPushButton(self.tr("Save..."))
        manual = QHBoxLayout()
        manual.addWidget(QLabel(self.tr("Layout:")))
        for w in (self.bits_combo, self.channel_combo, self.order_combo, self.msb_check, self.read_button, self.save_button):
            manual.addWidget(w)
        manual.addStretch()

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.dump)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addLayout(manual)
        layout.addWidget(split, 1)

        self.current = None  # (label, data, ext)
        self.table.itemSelectionChanged.connect(self.selected)
        self.read_button.clicked.connect(self.read_manual)
        self.save_button.clicked.connect(self.save)
        self.search()

    def search(self):
        self.candidates = SE.search(self.planes) if self.planes else []
        self.table.setRowCount(len(self.candidates))
        for row, c in enumerate(self.candidates):
            for col, v in enumerate((c.layout.label, c.kind + (f", {c.length:,} bytes" if c.length else ""), c.preview)):
                item = QTableWidgetItem(v)
                item.setToolTip(v)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        n = len(SE.layouts(self.planes)) if self.planes else 0
        channels = ", ".join(self.planes)
        if self.candidates:
            head = (
                f"<b>{len(self.candidates)} layout(s) read as a file or text</b> out of {n} tried "
                f"(channels {esc(channels)}). The best is {esc(SE.describe(self.candidates[0]))}."
            )
        else:
            head = (
                f"<b>No readable message</b> in {n} layouts (channels {esc(channels)}, bit planes 1 and 2, row and column "
                "order, both bit orders). An encrypted or compressed message without a header looks like noise; "
                "LSB Steganalysis estimates whether one is there."
            )
        if is_jpeg(self.filename):
            head += "<br><b>The file is a JPEG:</b> its pixel LSBs cannot carry a message; JPEG tools hide data in the coefficients."
        self.summary.setText(head)
        if self.candidates:
            self.table.selectRow(0)
        self.info_message.emit("LSB extraction search done")

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        c = self.candidates[rows[0].row()]
        data = SE.payload(self.planes, c)
        sig = identify(data)
        self.current = (c.layout.label, data, sig.ext if sig else ("txt" if c.kind.startswith("text") else "bin"))
        self.show_data(f"{SE.describe(c)}\n{len(data):,} bytes\n\n", data)

    def read_manual(self):
        lay = SE.Layout(self.channel_combo.currentText(), self.bits_combo.currentText(), self.order_combo.currentText(), self.msb_check.isChecked())
        if any(ch not in self.planes for ch in lay.channels):
            return
        data = SE.extract(self.planes, lay)
        sig = identify(data)
        self.current = (lay.label, data, sig.ext if sig else "bin")
        self.show_data(f"{lay.label}: {len(data):,} bytes (the whole capacity)\n\n", data)

    def show_data(self, header, data):
        self.dump.setPlainText(header + hexdump(data))

    def save(self):
        if self.current is None:
            self.read_manual()
        if self.current is None:
            return
        label, data, ext = self.current
        base = os.path.splitext(os.path.basename(self.filename or "image"))[0]
        path = save_bytes(self, data, f"{base}_{label.replace(' ', '_').replace('+', '')}.{ext}")
        if path:
            self.info_message.emit(f"Saved {len(data):,} bytes to {esc(path)}")
