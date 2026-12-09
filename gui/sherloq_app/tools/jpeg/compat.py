"""JPEG Compatibility: blocks of a lossless file that no JPEG decoder could produce."""

from __future__ import annotations


import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout

from gui.sherloq_app.core import jpeg_compat as JC
from gui.sherloq_app.tools.stego.common import Worker, is_jpeg
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "incompatible": "Incompatible blocks over the image",
    "evidence": "Evidence per block (-log10 p)",
    "off": "Frequencies off the lattice per block",
}


def _table_html(table: np.ndarray) -> str:
    rows = []
    for r in range(8):
        cells = "".join(f"<td align='right'>{v if v > 0 else '?'}</td>" for v in table[r])
        rows.append(f"<tr>{cells}</tr>")
    return "<table cellspacing='4'>" + "".join(rows) + "</table>"


class CompatWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.filename = filename
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(self.tr(v), k)
        self.summary = QLabel(self.tr("Estimating the quantization table and testing every block..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.table = QLabel()
        self.table.setTextFormat(Qt.RichText)
        self.table.setAlignment(Qt.AlignTop)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        self.viewer = ImageViewer(image, image)
        middle = QHBoxLayout()
        middle.addWidget(self.viewer, 1)
        middle.addWidget(self.table)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(middle)
        layout.addWidget(self.summary)
        self.result = None
        self.view_combo.currentIndexChanged.connect(self.render)
        self.worker = Worker(JC.analyse, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.result = result
        self.render()

    def render(self):
        c = self.result
        if c is None:
            return
        view = self.view_combo.currentData()
        shape = self.image.shape
        if view == "incompatible":
            base = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
            out = (base.astype(np.float32) * 0.5).astype(np.uint8)
            bad = JC.expand(c.incompatible, shape, c.origin) > 0
            out[bad] = (base[bad] * 0.3 + np.array([40, 40, 255]) * 0.7).astype(np.uint8)
            skipped = JC.expand(c.clipped, shape, c.origin) > 0
            out[skipped] = (out[skipped] * 0.4).astype(np.uint8)
        else:
            vals = c.log_p if view == "evidence" else c.off
            top = max(float(np.percentile(vals[c.tested], 99.9)) if c.tested.any() else 1.0, 1.0)
            norm = np.clip(JC.expand(vals, shape, c.origin) / top * 255, 0, 255).astype(np.uint8)
            out = cv.applyColorMap(norm, cv.COLORMAP_INFERNO)
            out[JC.expand(c.tested, shape, c.origin) == 0] = 0
        self.viewer.update_processed(out)
        note = ""
        if is_jpeg(self.filename or ""):
            note = (
                "<br><b>This file is a JPEG</b>: its own last compression puts every block on its lattice, so this "
                "test cannot see edits made before that save. Use it on PNG, TIFF or BMP files."
            )
        self.summary.setText(
            c.summary()
            + note
            + "<br><i>Untested: dark blocks hold clipped pixels (0 or 255). Edits that only shift brightness by a "
            "constant (the DC coefficient) are invisible here. A single isolated block can be noise; edits cover "
            "groups of blocks.</i>"
        )
        self.table.setText(
            "<b>Estimated luminance steps</b><br>(? = unknown, ≤ 3 = below the noise)<br>" + _table_html(c.table)
            if c.jpeg_history
            else ""
        )
        self.info_message.emit("JPEG compatibility updated")
