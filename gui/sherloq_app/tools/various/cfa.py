"""CFA Traces: where the camera's demosaicing pattern is missing.

A Bayer sensor sees green on half the pixels; demosaicing interpolates the
other half, which leaves a periodic trace. Pasted, resampled, blurred or
synthesized regions lack it, and a region pasted at an odd offset carries it
on the other lattice. JPEG compression below about quality 90 and resizing
erase it from the whole image; the summary says when that happened."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from gui.sherloq_app.core import cfa
from gui.sherloq_app.core.illuminant import value_render
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "prob": "Probability of no demosaicing trace",
    "trace": "Trace strength (dark = missing)",
    "flip": "Trace on the other lattice",
}


class CfaWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.block_spin = QSpinBox()
        self.block_spin.setRange(8, 128)
        self.block_spin.setSingleStep(8)
        self.block_spin.setValue(32)
        self.block_spin.setSuffix(" px")
        self.block_spin.setToolTip(
            "Block size: smaller blocks localize better, larger ones are steadier on weak traces "
            "(edge directed demosaicing in most cameras)."
        )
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
        self.viewer = ImageViewer(self.image, self.image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)

        self.block_spin.valueChanged.connect(self.compute)
        self.view_combo.currentIndexChanged.connect(self.render)
        if image.ndim != 3:
            self.summary.setText("<b>CFA traces need a colour image.</b>")
            return
        self.compute()

    def compute(self):
        if self.image.ndim != 3:
            return
        self.map = cfa.analyse(self.image, self.block_spin.value())
        self.render()

    def render(self):
        m = self.map
        if m is None:
            return
        view = self.view_combo.currentData()
        shape = self.image.shape[:2]
        if view == "trace":
            values = np.where(np.isfinite(m.feature), np.clip(m.feature, 0, None), np.nan)
            out = value_render(values, m.block, shape, top=max(2 * m.strength, 1e-3))
        elif view == "flip":
            values = np.where(np.isfinite(m.feature), m.flipped.astype(float), np.nan)
            out = value_render(values, m.block, shape, top=1.0)
        else:
            out = value_render(m.prob, m.block, shape, top=1.0)
        self.viewer.update_processed(out)
        self.summary.setText(
            cfa.CfaMap.summary(m)
            + "<br><i>Black blocks are flat (no texture to measure). A region pasted from another photo taken "
            "the same way and aligned to the same 2 x 2 grid keeps a valid trace and is not found. "
            "Test a suspicious area with Region Test (detector: CFA Traces).</i>"
        )
        self.info_message.emit("CFA traces updated")
