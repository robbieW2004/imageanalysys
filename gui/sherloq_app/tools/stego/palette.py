"""Palette Steganalysis: messages in the palette positions of GIF and 8 bit PNG.

Sample pair, RS and chi square tests on the position of every pixel's colour
in three palette orders (luminance, shortest colour path as EzStego sorts,
stored index), the palette itself (unused entries, text, order) and the
extraction of the position LSB plane."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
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
from gui.sherloq_app.core import stego_lsb as SL
from gui.sherloq_app.core import stego_palette as SP
from gui.sherloq_app.tools.stego.common import Worker, hexdump, save_bytes
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

COLORS = {"luminance": "tab:orange", "shortest colour path": "tab:purple", "palette index": "tab:blue"}
CELL = 24


def _analyse(filename, image):
    rep = SP.analyse(filename, image)
    found = []
    for o in rep.orders:
        planes = {"P": o.plane}
        for c in SE.search(planes):
            found.append((o.name, planes, c))
    return rep, found


def palette_view(rep: SP.PaletteReport, order: np.ndarray) -> np.ndarray:
    """Swatches of the palette in the given order, 16 per row; unused entries crossed."""
    pal = rep.source.palette
    counts = rep.source.counts
    n = len(order)
    rows = -(-n // 16)
    out = np.full((rows * CELL, 16 * CELL, 3), 128, np.uint8)
    for k, e in enumerate(order):
        y, x = (k // 16) * CELL, (k % 16) * CELL
        out[y + 1 : y + CELL - 1, x + 1 : x + CELL - 1] = pal[e][::-1]
        if counts[e] == 0:
            cv.line(out, (x + 2, y + 2), (x + CELL - 3, y + CELL - 3), (0, 0, 255), 1)
            cv.line(out, (x + CELL - 3, y + 2), (x + 2, y + CELL - 3), (0, 0, 255), 1)
        if k % 2 == 1:  # pairs that swap under LSB embedding share a frame
            cv.rectangle(out, (x - CELL, y), (x + CELL - 1, y + CELL - 1), (255, 255, 255), 1)
    return out


class PaletteWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename, self.image = filename, image
        self.report, self.found = None, []
        self.order_combo = QComboBox()
        self.order_combo.setToolTip(self.tr("Palette order whose position bits are shown"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([self.tr("Lowest bit of the position"), self.tr("Sample pair map"), self.tr("Palette in this order")])
        self.summary = QLabel(self.tr("Reading the palette..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.viewer = ImageViewer(image, image)
        figure = Figure()
        self.canvas = FigureCanvas(figure)
        self.axes = figure.subplots()
        figure.set_tight_layout(True)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([self.tr("Order"), self.tr("Layout"), self.tr("Content"), self.tr("Preview")])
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
        self.save_button = QPushButton(self.tr("Save payload..."))
        self.save_button.setEnabled(False)

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Order:")))
        top.addWidget(self.order_combo)
        top.addWidget(QLabel(self.tr("View:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.canvas)
        right.addWidget(self.table)
        right.addWidget(self.dump)
        split = QSplitter()
        split.addWidget(self.viewer)
        split.addWidget(right)
        bottom = QHBoxLayout()
        bottom.addWidget(self.summary, 1)
        bottom.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        layout.addLayout(bottom)

        self.order_combo.currentIndexChanged.connect(self.show_view)
        self.view_combo.currentIndexChanged.connect(self.show_view)
        self.table.itemSelectionChanged.connect(self.show_candidate)
        self.save_button.clicked.connect(self.save)
        self.worker = Worker(_analyse, filename, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.report, self.found = result
        rep = self.report
        text = rep.summary()
        if self.found:
            name, _, c = self.found[0]
            text = (
                f"<b>Readable content in the {name} position bits</b>: {c.kind} ({c.layout.label}), see the table. "
                "A short message hides from the statistics but not from extraction.<br>" + text
            )
        self.summary.setText(text)
        if rep.source is None:
            self.info_message.emit("Palette steganalysis: not a palette image")
            return
        self.order_combo.blockSignals(True)
        for o in rep.orders:
            self.order_combo.addItem(o.name)
        best = rep.best
        if best is not None:
            self.order_combo.setCurrentText(best.name)
        self.order_combo.blockSignals(False)
        self.axes.clear()
        x = np.arange(1, SL.STEPS + 1)
        for o in rep.orders:
            self.axes.plot(x, o.chi, color=COLORS.get(o.name, "black"), label=o.name)
        self.axes.set_xlabel(self.tr("Position in the image, row order (%)"))
        self.axes.set_ylabel(self.tr("Chi square probability"))
        self.axes.set_ylim(-0.02, 1.02)
        self.axes.legend(loc="upper right")
        self.axes.grid(True, alpha=0.3)
        self.canvas.draw_idle()
        self.table.setRowCount(len(self.found))
        for r, (name, _, c) in enumerate(self.found):
            for col, text in enumerate((name, c.layout.label, c.kind, c.preview[:80])):
                self.table.setItem(r, col, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        if not self.found:
            self.dump.setPlainText(self.tr("No layout of the position bits starts with a file signature or readable text."))
        self.show_view()
        self.info_message.emit("Palette steganalysis done")

    def _order(self):
        rep = self.report
        name = self.order_combo.currentText()
        for o in rep.orders:
            if o.name == name:
                return o
        return rep.orders[0] if rep.orders else None

    def show_view(self):
        rep = self.report
        if rep is None or rep.source is None:
            return
        o = self._order()
        if o is None:
            return
        v = self.view_combo.currentIndex()
        if v == 0:
            img = cv.cvtColor(((o.plane & 1) * 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
        elif v == 1:
            m = o.block_map
            img = np.zeros((*o.plane.shape, 3), np.uint8)
            if m.size:
                norm = np.clip(m / 0.5 * 255, 0, 255).astype(np.uint8)
                big = cv.resize(cv.applyColorMap(norm, cv.COLORMAP_INFERNO), (m.shape[1] * SL.BLOCK, m.shape[0] * SL.BLOCK), interpolation=cv.INTER_NEAREST)
                h, w = min(big.shape[0], img.shape[0]), min(big.shape[1], img.shape[1])
                img[:h, :w] = big[:h, :w]
        else:
            orders = {"luminance": SP.luminance_order, "shortest colour path": SP.path_order}
            pal = rep.source.palette
            order = orders[o.name](pal) if o.name in orders else np.arange(len(pal))
            img = palette_view(rep, order)
        self.viewer.update_original(img if v == 2 else self.image)
        self.viewer.update_processed(img)

    def show_candidate(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.save_button.setEnabled(False)
            return
        name, planes, c = self.found[rows[0].row()]
        self.dump.setPlainText(hexdump(c.head))
        self.save_button.setEnabled(True)

    def save(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        name, planes, c = self.found[rows[0].row()]
        path = save_bytes(self, SE.payload(planes, c), "payload.bin")
        if path:
            self.info_message.emit(f"Payload saved to {path}")
