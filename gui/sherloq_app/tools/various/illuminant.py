"""Illuminant Map: the light colour estimated cell by cell.

A pasted object lit by other light (or recoloured to blend in) tends to keep
a light colour that disagrees with its surroundings. The map shows each
cell's estimate, its angle to the whole image's estimate, or its
disagreement with the neighbouring cells."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from gui.sherloq_app.core import illuminant as I
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "contrast": "Disagreement with neighbouring cells",
    "colour": "Light colour (relative to the whole image)",
    "angle": "Angle to the whole image's light",
}
METHODS = {"grey": "Grey pixels (robust to surface colour)", "edge": "Gray edge (all textured pixels)"}


class IlluminantWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.method_combo = QComboBox()
        for k, v in METHODS.items():
            self.method_combo.addItem(v, k)
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(v, k)
        self.cell_spin = QSpinBox()
        self.cell_spin.setRange(8, 128)
        self.cell_spin.setSingleStep(8)
        self.cell_spin.setValue(24)
        self.cell_spin.setSuffix(" px")
        self.cell_spin.setToolTip("Cell size: smaller cells localize better but each estimate is noisier.")
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Method:")))
        top.addWidget(self.method_combo)
        top.addWidget(QLabel(self.tr("Cell:")))
        top.addWidget(self.cell_spin)
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()

        self.map = None
        self.viewer = ImageViewer(self.image, self.image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)

        self.method_combo.currentIndexChanged.connect(self.compute)
        self.cell_spin.valueChanged.connect(self.compute)
        self.view_combo.currentIndexChanged.connect(self.render)
        if image.ndim != 3:
            self.summary.setText("<b>The illuminant map needs a colour image.</b>")
            return
        self.compute()

    def compute(self):
        if self.image.ndim != 3:
            return
        self.map = I.illuminant_map(self.image, cell=self.cell_spin.value(), method=self.method_combo.currentData())
        self.contrast = I.neighbour_contrast(self.map)
        self.render()

    def render(self):
        if self.map is None:
            return
        view = self.view_combo.currentData()
        shape = self.image.shape[:2]
        if view == "colour":
            out = I.colour_render(self.map, shape)
        elif view == "angle":
            out = I.value_render(self.map.angle, self.map.cell, shape)
        else:
            out = I.value_render(self.contrast, self.map.cell, shape)
        self.viewer.update_processed(out)
        c = self.contrast[np.isfinite(self.contrast)]
        extra = ""
        if len(c):
            extra = (
                f" Disagreement with neighbours: median {np.median(c):.1f} deg, "
                f"99th percentile {np.percentile(c, 99):.1f} deg."
            )
        self.summary.setText(
            self.map.summary()
            + extra
            + "<br><i>Surface colours also move these estimates: look for a whole object that disagrees with "
            "surroundings of similar material, then test it with Region Test (detector: Illuminant Map). "
            "Black cells are clipped, dark or flat.</i>"
        )
        self.info_message.emit("Illuminant map updated")
