"""Blur & Sharpness: edge blur width and sharpening halos, cell by cell.

Every clean edge is measured twice: its blur width from the gradient lost
when it is blurred again (Zhuo and Sim), and the bright and dark rims that
unsharp masking leaves along it. Cells are compared with a wide window around
them; a pasted object with other focus, or a region blurred or sharpened by
hand, stands out where depth of field alone would change smoothly."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from gui.sherloq_app.core import blur as B
from gui.sherloq_app.core.illuminant import value_render
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "bz": "Blur differing from the surroundings (robust units)",
    "sigma": "Edge blur width (pixels)",
    "edges": "Measured edges coloured by blur width",
    "sz": "Sharpening differing from the surroundings (robust units, + sharper)",
    "over": "Sharpening rim height (share of the edge step)",
}


class BlurWorker(QThread):
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, cell):
        super().__init__()
        self.image, self.cell = image, cell

    def run(self):
        try:
            self.result_ready.emit(B.analyse(self.image, self.cell))
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"{type(e).__name__}: {e}")


def edge_render(image: np.ndarray, res: B.BlurResult) -> np.ndarray:
    """Edge pixels coloured by blur width (blue sharp, red blurred) over the darkened image."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    out = cv.cvtColor(gray // 3, cv.COLOR_GRAY2BGR)
    s = np.clip(res.edge_sigma / 3.0, 0, 1)
    col = cv.applyColorMap((s * 255).astype(np.uint8), cv.COLORMAP_JET)
    e = cv.dilate(res.edges.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    out[e] = col[e]
    return out


class BlurWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.result = None
        self.cell_spin = QSpinBox()
        self.cell_spin.setRange(16, 128)
        self.cell_spin.setSingleStep(16)
        self.cell_spin.setValue(B.CELL)
        self.cell_spin.setSuffix(" px")
        self.cell_spin.setToolTip("Cell size: smaller cells localize better, larger ones hold more edges.")
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(v, k)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Cell:")))
        top.addWidget(self.cell_spin)
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        self.viewer = ImageViewer(image, image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)
        self.cell_spin.valueChanged.connect(self.compute)
        self.view_combo.currentIndexChanged.connect(self.render)
        self.compute()

    def compute(self):
        self.summary.setText(self.tr("Measuring edge blur and sharpening..."))
        self.cell_spin.setEnabled(False)
        self.worker = BlurWorker(self.image, self.cell_spin.value())
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(self.failed)
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, res):
        self.cell_spin.setEnabled(True)
        self.result = res
        self.render()
        self.info_message.emit("Blur and sharpness measured")

    def failed(self, message):
        self.cell_spin.setEnabled(True)
        self.summary.setText(f"<b>Error:</b> {message}")

    def render(self):
        r = self.result
        if r is None:
            return
        v = self.view_combo.currentData()
        shape = self.image.shape[:2]
        if v == "bz":
            out = value_render(r.blur_z, r.cell, shape, top=8.0)
        elif v == "sigma":
            out = value_render(r.sigma, r.cell, shape, top=4.0)
        elif v == "edges":
            out = edge_render(self.image, r)
        elif v == "sz":
            out = value_render(np.maximum(r.sharp_z, 0), r.cell, shape, top=8.0)
        else:
            out = value_render(r.overshoot, r.cell, shape, top=0.2)
        self.viewer.update_processed(out)
        self.summary.setText(
            r.summary()
            + "<br><i>Black cells hold no clean edge. Blur width is in pixels of this image (a perfectly sharp edge "
            "reads about 0.5). On the benchmark the blur map found spliced regions best of the tools tested; "
            "sharpening of a region is found only weakly. Test a suspicious object with Region Test.</i>"
        )
