"""Chromatic Aberration: do the colour fringes agree with one lens?

A lens scales the red and blue images slightly against the green one about
its optical centre, so the shift of each colour channel grows with the
distance from that centre and points along the radius. A pasted region keeps
the shifts of the place it came from. The tool measures the shift block by
block, fits one radial model and shows each block's departure from it."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from gui.sherloq_app.core import chromatic as C
from gui.sherloq_app.core.illuminant import value_render
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "z": "Departure from the lens model (robust z)",
    "red": "Red shift vectors (white measured, cyan model, red departing)",
    "blue": "Blue shift vectors (white measured, cyan model, red departing)",
    "px": "Departure from the lens model (pixels)",
}


class ChromaticWorker(QThread):
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, block):
        super().__init__()
        self.image, self.block = image, block

    def run(self):
        try:
            self.result_ready.emit(C.analyse(self.image, self.block))
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"{type(e).__name__}: {e}")


class ChromaticWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.block_spin = QSpinBox()
        self.block_spin.setRange(32, 256)
        self.block_spin.setSingleStep(16)
        self.block_spin.setValue(96)
        self.block_spin.setSuffix(" px")
        self.block_spin.setToolTip("Block size: smaller blocks localize better, larger ones measure more precisely.")
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(v, k)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Block:")))
        top.addWidget(self.block_spin)
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()

        self.map = None
        self.worker = None
        self.viewer = ImageViewer(self.image, self.image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)

        self.block_spin.valueChanged.connect(self.compute)
        self.view_combo.currentIndexChanged.connect(self.render)
        if image.ndim != 3:
            self.summary.setText("<b>Chromatic aberration needs a colour image.</b>")
            return
        self.compute()

    def compute(self):
        if self.image.ndim != 3:
            return
        self.summary.setText("Measuring the colour channel shifts...")
        self.block_spin.setEnabled(False)
        self.worker = ChromaticWorker(self.image, self.block_spin.value())
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(self.failed)
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.block_spin.setEnabled(True)
        self.map = result
        self.render()

    def failed(self, message):
        self.block_spin.setEnabled(True)
        self.summary.setText(f"<b>Error:</b> {message}")

    def render(self):
        m = self.map
        if m is None:
            return
        view = self.view_combo.currentData()
        shape = self.image.shape[:2]
        if view in ("red", "blue"):
            out = C.render_vectors(self.image, m, view)
        elif view == "px":
            out = value_render(m.deviation, m.block, shape)
        else:
            out = value_render(m.z, m.block, shape, top=10.0)
        self.viewer.update_processed(out)
        self.summary.setText(
            m.summary()
            + "<br><i>Black blocks are flat or have colour edges the channels disagree on. The z map saturates "
            "at 10; a whole object departing in the same direction is the pattern to look for. Test it with "
            "Region Test (detector: Chromatic Aberration).</i>"
        )
        self.info_message.emit("Chromatic aberration updated")
