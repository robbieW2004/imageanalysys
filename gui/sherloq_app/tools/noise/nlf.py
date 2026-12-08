"""Noise Level Function: each block's noise against the image's own noise curve.

Camera noise depends on brightness, so raw noise maps light up bright areas
and miss dim ones. This tool fits the photo's noise level function (noise
against brightness) and shows how far every block departs from it: blue
blocks are cleaner than their brightness predicts (smoothed, upscaled,
inpainted, generated), red ones noisier (pasted from a noisier source or with
noise added). The scatter plot shows every block and the fitted curve, so a
pasted region that follows another camera's curve appears as its own cloud."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from gui.sherloq_app.core import nlf as N
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "ratio": "Noise against the curve (blue = cleaner, red = noisier)",
    "flags": "Candidate regions (factor of 2 or more)",
    "sigma": "Raw block noise (bright = noisy)",
}


def diverging(values: np.ndarray, top: float = 1.0) -> np.ndarray:
    """BGR map: negative blue, positive red, zero dark grey, NaN black."""
    good = np.isfinite(values)
    t = np.clip(np.nan_to_num(values) / top, -1, 1)
    out = np.empty((*values.shape, 3), np.float32)
    grey = 40
    out[..., 0] = grey + np.clip(-t, 0, 1) * (255 - grey)
    out[..., 2] = grey + np.clip(t, 0, 1) * (255 - grey)
    out[..., 1] = grey * (1 - np.abs(t))
    out[~good] = 0
    return out.astype(np.uint8)


class NoiseLevelWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(self.tr(v), k)
        self.summary = QLabel(self.tr("Measuring block noise..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()

        self.viewer = ImageViewer(image, image)
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.axes = self.figure.subplots()
        plot = QWidget()
        plot_layout = QVBoxLayout(plot)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(self.canvas)
        splitter = QSplitter()
        splitter.addWidget(self.viewer)
        splitter.addWidget(plot)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(splitter)
        layout.addWidget(self.summary)
        self.result = None
        self.view_combo.currentIndexChanged.connect(self.render)
        self.worker = Worker(N.analyse, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.result = result
        self.plot()
        self.render()

    def plot(self):
        m = self.result
        ax = self.axes
        ax.clear()
        ok = m.ok
        if ok.any():
            ax.scatter(m.mean[ok], m.sigma[ok], s=3, c="0.6", alpha=0.5, linewidths=0, label="blocks")
            for sign, colour, name in ((-1, "tab:blue", "too clean"), (1, "tab:red", "too noisy")):
                sel = ok & (m.flags == sign)
                if sel.any():
                    ax.scatter(m.mean[sel], m.sigma[sel], s=6, c=colour, linewidths=0, label=name)
        if m.usable:
            x = np.linspace(0, 255, 256)
            y = m.expected(x)
            ax.plot(x, y, "k", lw=1.5, label="noise curve")
            ax.plot(x, y * 2, "k--", lw=0.8)
            ax.plot(x, y / 2, "k--", lw=0.8)
            top = np.quantile(m.sigma[ok], 0.99) if ok.any() else 1
            ax.set_ylim(0, max(top, m.noise.max() * 2.2))
        ax.set_xlim(0, 255)
        ax.set_xlabel(self.tr("block brightness"))
        ax.set_ylabel(self.tr("block noise (grey levels)"))
        ax.legend(loc="upper left", fontsize="small")
        self.figure.tight_layout()
        self.canvas.draw()

    def render(self):
        if self.result is None:
            return
        m = self.result
        shape = self.image.shape[:2]
        view = self.view_combo.currentData()
        if view == "flags":
            values = np.where(np.isfinite(m.ratio), m.flags.astype(float), np.nan)
            out = diverging(N.expand(values, shape, m.block))
        elif view == "sigma":
            values = np.where(m.ok, m.sigma, np.nan)
            top = np.nanquantile(values, 0.98) if m.ok.any() else 1
            out = diverging(N.expand(values / max(top, 1e-6), shape, m.block))
        else:
            out = diverging(N.expand(m.ratio, shape, m.block))
        self.viewer.update_processed(out)
        self.summary.setText(
            m.summary()
            + "<br><i>Black blocks are textured, clipped or too small to measure. Each block is compared with "
            "other blocks of the same brightness; the dashed lines in the plot mark half and twice the curve. "
            "Test a suspicious area with Region Test (detector: Noise Level Function).</i>"
        )
        self.info_message.emit("Noise level function updated")
