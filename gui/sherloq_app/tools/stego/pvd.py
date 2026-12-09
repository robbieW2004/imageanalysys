"""PVD Steganalysis: messages hidden by pixel value differencing.

Compares the difference histogram of the embedding pixel pairs with that of
the pairs shifted by one pixel, for every channel, scan order, range table
and leading part of the image, estimates the share of embedded pairs and
reads the message bits out of the pair differences."""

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

from gui.sherloq_app.core import stego_pvd as PV
from gui.sherloq_app.core.signatures import file_end, identify, printable_run
from gui.sherloq_app.tools.stego.common import Worker, hexdump, save_bytes
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

SHOWN = 24  # hypotheses listed


def pair_map(image: np.ndarray, res: PV.PVDResult, bits: bool) -> np.ndarray:
    """Per pixel pair of the result's channel and order: |d| (log scaled) or the bits a pair carries."""
    planes = PV.channels_of(image)
    chans = ["R", "G", "B"] if res.channel == "RGB" else [res.channel]
    acc = None
    for c in chans:
        p = planes[c] if res.order == "rows" else planes[c].T
        h, w = p.shape
        seq = p.reshape(-1)
        n = len(seq) // 2
        d = np.abs(seq[1 : 2 * n : 2] - seq[0 : 2 * n : 2])
        if bits:
            t = np.asarray(PV.TABLES[res.table])
            k = PV._range_index(d, res.table)
            v = np.log2(t[k + 1] - t[k]) * PV._usable(seq[0 : 2 * n : 2], seq[1 : 2 * n : 2], res.table)
        else:
            v = np.log1p(d.astype(float))
        full = np.zeros(h * w)
        full[0 : 2 * n : 2], full[1 : 2 * n : 2] = v, v
        full = full.reshape(h, w)
        if res.order != "rows":
            full = full.T
        acc = full if acc is None else acc + full
    acc /= len(chans)
    norm = np.clip(acc / max(float(acc.max()), 1e-9) * 255, 0, 255).astype(np.uint8)
    return cv.applyColorMap(norm, cv.COLORMAP_VIRIDIS)


def stream_payload(rep: PV.PVDReport, full: bytes) -> bytes:
    body = full[rep.start :]
    if rep.length is not None:
        return body[: rep.length]
    if rep.kind.startswith("text"):
        return body[: printable_run(body)]
    sig = identify(body)
    end = file_end(body, 0, sig) if sig else None
    return body[:end] if end else body


class PVDWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.report = None
        self.rows = []
        self.view_combo = QComboBox()
        self.view_combo.addItems([self.tr("Pair differences"), self.tr("Bits per pair")])
        self.view_combo.setToolTip(self.tr("Map of the selected channel and order: difference of each pixel pair, or the bits PVD would hide in it"))
        self.summary = QLabel(self.tr("Testing pixel pairs..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.viewer = ImageViewer(image, image)
        figure = Figure()
        self.canvas = FigureCanvas(figure)
        self.axes = figure.subplots()
        figure.set_tight_layout(True)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [self.tr("Channel"), self.tr("Order"), self.tr("Table"), self.tr("Pairs tested"), self.tr("Embedded share"), self.tr("z")]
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
        self.save_button = QPushButton(self.tr("Save message bits..."))
        self.save_button.setEnabled(False)

        top = QHBoxLayout()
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

        self.view_combo.currentIndexChanged.connect(self.show_view)
        self.table.itemSelectionChanged.connect(self.show_selected)
        self.save_button.clicked.connect(self.save)
        self.worker = Worker(PV.analyse, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, rep):
        self.report = rep
        self.summary.setText(
            rep.summary()
            + "<br><i>Histogram: |difference| of the embedding pairs (pixels 0 and 1, 2 and 3, ...) against the pairs shifted by one "
            "and the perpendicular pairs; "
            "PVD makes the first flat between the range bounds (dotted). Embedded share: least squares fit of that flattening.</i>"
        )
        self.rows = sorted(rep.results, key=lambda r: -r.z)[:SHOWN]
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            for col, text in enumerate((r.channel, r.order, r.table, f"first {r.prefix:.0%}", f"{r.rate:.1%}", f"{r.z:.1f}")):
                self.table.setItem(i, col, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.save_button.setEnabled(bool(rep.flagged))
        if self.rows:
            self.table.selectRow(0)
        self.dump.setPlainText(hexdump(rep.stream) if rep.stream else self.tr("No message read: no PVD embedding found."))
        self.info_message.emit("PVD steganalysis done")

    def selected(self) -> PV.PVDResult | None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            return self.rows[rows[0].row()]
        return self.report.best if self.report else None

    def show_selected(self):
        r = self.selected()
        if r is None:
            return
        self.axes.clear()
        top = 64
        x = np.arange(top)
        hr = r.h_shifted * r.h_aligned.sum() / max(r.h_shifted.sum(), 1)
        self.axes.bar(x, r.h_aligned[:top], width=1.0, color="tab:orange", alpha=0.6, label=self.tr("embedding pairs"))
        self.axes.plot(x, hr[:top], color="tab:blue", label=self.tr("shifted pairs"))
        if r.h_perpendicular is not None:
            hv = r.h_perpendicular * r.h_aligned.sum() / max(r.h_perpendicular.sum(), 1)
            self.axes.plot(x, hv[:top], color="tab:green", label=self.tr("perpendicular pairs"))
        for b in PV.TABLES[r.table]:
            if 0 < b < top:
                self.axes.axvline(b - 0.5, color="gray", linestyle=":")
        self.axes.set_xlabel(self.tr("|difference| of the pair"))
        self.axes.set_ylabel(self.tr("pairs"))
        self.axes.set_title(f"{r.label}: {r.rate:.0%}, z {r.z:.1f}", fontsize=9)
        self.axes.legend(loc="upper right")
        self.canvas.draw_idle()
        self.show_view()

    def show_view(self):
        r = self.selected()
        if r is None:
            return
        img = pair_map(self.image, r, self.view_combo.currentIndex() == 1)
        self.viewer.update_original(self.image)
        self.viewer.update_processed(img)

    def save(self):
        rep = self.report
        if rep is None or rep.source is None:
            return
        full = PV.read_stream(PV.channels_of(self.image), rep.source)
        data = stream_payload(rep, full) if rep.kind else full
        path = save_bytes(self, data, "pvd_message.bin")
        if path:
            self.info_message.emit(f"Message bits saved to {path}")
