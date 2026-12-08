"""LSB Steganalysis: is there a message in the pixels' lowest bits?

Chi square attack, RS analysis and sample pair analysis per channel, with
the chi square curve over the image in scan order and a block map of the
sample pair estimate."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSpinBox, QSplitter, QVBoxLayout

from gui.sherloq_app.core import stego_lsb as SL
from gui.sherloq_app.core import stego_extract as SE
from gui.sherloq_app.tools.stego.common import Worker, is_jpeg
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

COLORS = {"Red": "tab:red", "Green": "tab:green", "Blue": "tab:blue", "Alpha": "tab:gray", "Gray": "black"}


def _analyse(filename, image, block):
    planes = SE.load_planes(filename, image)
    # back to the layout stego_lsb expects: gray, or B, G, R (, A)
    if "R" in planes:
        stack = [planes["B"], planes["G"], planes["R"]] + ([planes["A"]] if "A" in planes else [])
        img = np.dstack(stack)
    else:
        img = next(iter(planes.values()))
    return SL.analyse(img, block, lossy=is_jpeg(filename)), img.shape[:2]


class LsbWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename, self.image = filename, image
        self.block_spin = QSpinBox()
        self.block_spin.setRange(16, 256)
        self.block_spin.setSingleStep(16)
        self.block_spin.setValue(SL.BLOCK)
        self.block_spin.setSuffix(" px")
        self.block_spin.setToolTip(self.tr("Block size of the map: smaller blocks localize, larger ones are steadier"))
        self.summary = QLabel(self.tr("Analysing the LSB planes..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.viewer = ImageViewer(image, image)
        figure = Figure()
        self.canvas = FigureCanvas(figure)
        self.axes = figure.subplots()
        figure.set_tight_layout(True)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Map block:")))
        top.addWidget(self.block_spin)
        top.addStretch()
        split = QSplitter()
        split.addWidget(self.viewer)
        split.addWidget(self.canvas)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        layout.addWidget(self.summary)
        self.block_spin.valueChanged.connect(self.compute)
        self.worker = None
        self.compute()

    def compute(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.summary.setText(self.tr("Analysing the LSB planes..."))
        self.worker = Worker(_analyse, self.filename, self.image, self.block_spin.value())
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        report, shape = result
        self.axes.clear()
        x = np.arange(1, SL.STEPS + 1)
        for c in report.channels:
            self.axes.plot(x, c.chi, color=COLORS.get(c.name, "black"), label=c.name)
        self.axes.set_xlabel(self.tr("Position in the image, row order (%)"))
        self.axes.set_ylabel(self.tr("Chi square probability (sliding window)"))
        self.axes.set_ylim(-0.02, 1.02)
        self.axes.legend(loc="upper right")
        self.axes.grid(True, alpha=0.3)
        self.canvas.draw_idle()
        m = report.block_map
        heat = np.zeros((*self.image.shape[:2], 3), np.uint8)
        if m.size:
            norm = np.clip(m / 0.5 * 255, 0, 255).astype(np.uint8)
            big = cv.resize(cv.applyColorMap(norm, cv.COLORMAP_INFERNO), (m.shape[1] * report.block, m.shape[0] * report.block), interpolation=cv.INTER_NEAREST)
            h, w = min(big.shape[0], heat.shape[0]), min(big.shape[1], heat.shape[1])
            heat[:h, :w] = big[:h, :w]
        self.viewer.update_processed(heat)
        self.summary.setText(
            report.summary()
            + "<br><i>The map shows the sample pair estimate per block (bright = 0.5 bits per pixel or more): a message "
            "that does not fill the image shows where it was written. The curve stays near 1 over the part of the image "
            "a sequential message covers.</i>"
        )
        self.info_message.emit("LSB steganalysis done")
