"""JPEG Steganalysis: messages in the DCT coefficients (JSteg, F5 style).

Recovers the quantized coefficients from the decoded image and the file's
own table, runs the chi square attack on the coefficient pairs and estimates
F5 shrinkage by calibration."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout

from gui.sherloq_app.core import stego_jpeg as SJ
from gui.sherloq_app.core.jpeg import file_tables, ijg_quality_from_tables
from gui.sherloq_app.tools.stego.common import Worker, is_jpeg
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive


def _analyse(filename, image):
    tables = file_tables(filename) if filename else None
    if tables and 0 in tables:
        q, err = ijg_quality_from_tables(tables[0], tables.get(1))
        note = f"the file's own table (nearest IJG quality {q}{', exact' if err == 0 else ''})."
        return SJ.analyse(image, tables[0], note)
    return SJ.analyse(image, None)


class JpegStegoWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.summary = QLabel(self.tr("Recovering the DCT coefficients..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        figure = Figure()
        self.canvas = FigureCanvas(figure)
        self.ax_chi, self.ax_hist = figure.subplots(1, 2)
        figure.set_tight_layout(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.summary)
        self.not_jpeg = not is_jpeg(filename)
        self.worker = Worker(_analyse, filename, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, r):
        self.ax_chi.clear()
        self.ax_chi.plot(np.arange(1, len(r.jsteg) + 1), r.jsteg, color="tab:blue")
        self.ax_chi.set_ylim(-0.02, 1.02)
        self.ax_chi.set_xlabel(self.tr("Share of the blocks in file order (%)"))
        self.ax_chi.set_ylabel(self.tr("Chi square probability (JSteg)"))
        self.ax_chi.grid(True, alpha=0.3)
        self.ax_hist.clear()
        if r.betas:
            self.ax_hist.bar(np.arange(len(r.betas)), r.betas, color="tab:orange")
            self.ax_hist.axhline(SJ.BETA_FLAG, color="tab:red", linestyle="--", linewidth=1)
            self.ax_hist.set_xticks(np.arange(len(r.betas)), [f"mode {m}" for m in SJ.MODES[: len(r.betas)]])
        self.ax_hist.set_ylabel(self.tr("F5 beta (calibration)"))
        self.ax_hist.grid(True, alpha=0.3, axis="y")
        self.canvas.draw_idle()
        text = r.summary()
        if self.not_jpeg:
            text = "<b>The file is not a JPEG</b>; the analysis assumes it is a decoded JPEG saved losslessly.<br>" + text
        self.summary.setText(
            text + "<br><i>Histogram preserving and modern adaptive embedding (OutGuess corrections, J-UNIWARD, UERD) "
            "is not detected by these attacks.</i>"
        )
        self.info_message.emit("JPEG steganalysis done")
