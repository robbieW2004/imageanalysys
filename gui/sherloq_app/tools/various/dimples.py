"""JPEG Dimples: where the camera encoder's corner artifact is missing.

Camera encoders that round the DCT down or up leave one slightly darker or
brighter pixel at the same position of every 8 x 8 block. The tool finds that
position in the whole image (which also gives the JPEG grid and any crop)
and maps, window by window, how much of the dimple is there: pasted,
generated, resampled or retouched content lacks it, and content pasted from
another JPEG carries it on another grid."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from gui.sherloq_app.core import dimples as D
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "lack": "Share of the dimple missing (bright = missing)",
    "strength": "Dimple strength against the whole image",
    "grid": "Dimple on another grid",
}


def _heat(values: np.ndarray, top: float) -> np.ndarray:
    """INFERNO heat map of a full size array; NaN is black."""
    good = np.isfinite(values)
    norm = np.zeros(values.shape, np.uint8)
    norm[good] = np.clip(values[good] / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)
    out = cv.applyColorMap(norm, cv.COLORMAP_INFERNO)
    out[~good] = 0
    return out


class DimplesWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.step_spin = QSpinBox()
        self.step_spin.setRange(16, 256)
        self.step_spin.setSingleStep(16)
        self.step_spin.setValue(D.STEP)
        self.step_spin.setSuffix(" px")
        self.step_spin.setToolTip(
            "Map step: windows are twice this size. Smaller windows localize better, "
            "larger ones find weaker dimples."
        )
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(v, k)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Step:")))
        top.addWidget(self.step_spin)
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()

        self.map = None
        self.viewer = ImageViewer(self.image, self.image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)

        self.step_spin.valueChanged.connect(self.compute)
        self.view_combo.currentIndexChanged.connect(self.render)
        self.compute()

    def compute(self):
        self.map = D.analyse(self.image, self.step_spin.value())
        self.render()

    def render(self):
        m = self.map
        if m is None:
            return
        shape = self.image.shape[:2]
        view = self.view_combo.currentData()
        if not m.present:
            out = np.zeros((*shape, 3), np.uint8)
        elif view == "strength":
            out = _heat(D.expand(m.relative, shape, m.step), 1.5)
        elif view == "grid":
            values = np.where(np.isfinite(m.local), m.moved.astype(float), np.nan)
            out = _heat(D.expand(values, shape, m.step), 1.0)
        else:
            lack = np.clip(1 - m.relative, 0, 1)
            lack[m.moved] = 1
            out = _heat(D.expand(lack, shape, m.step), 1.0)
        self.viewer.update_processed(out)
        self.summary.setText(
            m.summary()
            + "<br><i>Black windows are flat (nothing to measure) or lie outside the map. Smooth, dark or "
            "saturated areas carry a weaker dimple, so isolated windows mean little; look for a region "
            "with a clear outline. Test a suspicious area with Region Test (detector: JPEG Dimples).</i>"
        )
        self.info_message.emit("JPEG dimples updated")
