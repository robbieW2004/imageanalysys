"""BPCS Steganalysis: data hidden in the complex blocks of every bit plane.

Shows a bit plane with its 8 x 8 blocks marked by complexity, the complexity
histogram of each plane around the detected threshold, the tested channels
and codings, and the data read out of the complex blocks."""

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
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from gui.sherloq_app.core import stego_bpcs as BP
from gui.sherloq_app.core.signatures import file_end, identify, printable_run
from gui.sherloq_app.tools.stego.common import Worker, hexdump, save_bytes
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


def plane_view(channel: np.ndarray, coding: str, plane: int, k0: int) -> np.ndarray:
    """The bit plane in gray, its complex blocks (complexity k0 or more) tinted
    red, those that look random (complexity within 0.1 of 0.5) more strongly."""
    p = BP.bit_planes(channel, coding)[plane]
    h, w = p.shape[0] // BP.B * BP.B, p.shape[1] // BP.B * BP.B
    c = BP.complexity_counts(BP.blocks(p)).reshape(h // BP.B, w // BP.B)
    big = np.repeat(np.repeat(c, BP.B, 0), BP.B, 1)
    gray = (p * 200 + 28).astype(np.uint8)
    out = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    tint = np.zeros_like(out[:h, :w])
    tint[big >= k0] = (0, 0, 160)
    tint[np.abs(big / BP.MAXC - 0.5) < 0.1] = (0, 0, 255)
    out[:h, :w] = cv.addWeighted(out[:h, :w], 0.6, tint, 0.4, 0)
    return out


class BPCSWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.report = None
        self.rows = []
        self.plane_spin = QSpinBox()
        self.plane_spin.setRange(0, 7)
        self.plane_spin.setValue(3)
        self.plane_spin.setToolTip(self.tr("Bit plane shown (0 = least significant)"))
        self.summary = QLabel(self.tr("Measuring block complexity..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.viewer = ImageViewer(image, image)
        figure = Figure()
        self.canvas = FigureCanvas(figure)
        self.axes = figure.subplots()
        figure.set_tight_layout(True)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [self.tr("Channel"), self.tr("Coding"), self.tr("alpha0"), self.tr("Replaced share"), self.tr("z"), self.tr("Planes")]
        )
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
        self.save_button = QPushButton(self.tr("Save block data..."))
        self.save_button.setEnabled(False)

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Bit plane:")))
        top.addWidget(self.plane_spin)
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

        self.plane_spin.valueChanged.connect(self.show_selected)
        self.table.itemSelectionChanged.connect(self.show_selected)
        self.save_button.clicked.connect(self.save)
        self.worker = Worker(BP.analyse, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, rep):
        self.report = rep
        self.summary.setText(
            rep.summary()
            + "<br><i>Plane view: red blocks are complex enough to carry data (alpha0 or more), bright red ones look random. "
            "Histogram: blocks of the shown plane by complexity; BPCS leaves a gap right above alpha0 (dotted).</i>"
        )
        self.rows = sorted(rep.results, key=lambda r: -r.z)
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            coding = "Gray code" if r.coding == "gray" else "binary"
            for col, text in enumerate((r.channel, coding, f"{r.alpha0:.2f}", f"{r.share:.0%}", f"{r.z:.1f}", ", ".join(map(str, r.used)))):
                self.table.setItem(i, col, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.save_button.setEnabled(bool(rep.stream))
        self.dump.setPlainText(hexdump(rep.stream) if rep.stream else self.tr("No data read."))
        if self.rows:
            self.table.selectRow(0)
        self.info_message.emit("BPCS steganalysis done")

    def selected(self) -> BP.BPCSResult | None:
        if self.report is None:
            return None
        rows = self.table.selectionModel().selectedRows()
        return self.rows[rows[0].row()] if rows else self.report.best

    def show_selected(self):
        r = self.selected()
        if r is None:
            return
        p = self.plane_spin.value()
        st = r.planes[p]
        self.axes.clear()
        x = np.arange(BP.MAXC + 1) / BP.MAXC
        self.axes.bar(x, st.hist, width=1 / BP.MAXC, color="tab:blue")
        self.axes.axvline(r.alpha0 - 0.5 / BP.MAXC, color="tab:red", linestyle=":")
        self.axes.set_xlabel(self.tr("block complexity"))
        self.axes.set_ylabel(self.tr("blocks"))
        self.axes.set_title(f"{r.channel} plane {p} ({r.coding}): {st.observed:.0f} blocks above alpha0, {st.expected:.0f} expected", fontsize=9)
        self.canvas.draw_idle()
        chans = BP.channels_of(self.image)
        img = plane_view(chans[r.channel], r.coding, p, r.k0)
        self.viewer.update_original(self.image)
        self.viewer.update_processed(img)

    def save(self):
        rep = self.report
        if rep is None or not rep.stream:
            return
        if rep.read is not None:
            ch, coding, k0 = rep.read
        else:
            ch, coding, k0 = rep.best.channel, rep.best.coding, rep.best.k0
        full = BP.read_stream(BP.channels_of(self.image)[ch], coding, k0)
        body = full[rep.start :]
        if rep.length is not None:
            body = body[: rep.length]
        elif rep.kind.startswith("text"):
            body = body[: printable_run(body)]
        else:
            sig = identify(body)
            end = file_end(body, 0, sig) if sig else None
            body = body[:end] if end else body
        path = save_bytes(self, body, "bpcs_data.bin")
        if path:
            self.info_message.emit(f"Block data saved to {path}")
