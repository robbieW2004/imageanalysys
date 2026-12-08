"""JPEG Grid Map: the 8 x 8 grid origin of every region from its DCT zeros.

A decoded JPEG has many DCT coefficients equal to zero on its own grid and
few on any other. Every pixel votes for the grid origin with the most zeros;
the image's grid is the most voted origin, and windows where it is missing or
where another origin wins mark content that did not go through the same JPEG
compression: pasted from a PNG or another JPEG at an offset, generated,
resampled or retouched, then saved losslessly. A final JPEG save on the same
grid gives every region that grid again and hides this evidence."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout

from gui.sherloq_app.core import jpeg_grid as JG
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "lack": "Share of the image's grid missing (bright = missing)",
    "votes": "Pixel votes (main grid dark, other origins in colour)",
    "foreign": "Windows carrying a different grid",
}


def _heat(values, top):
    good = np.isfinite(values)
    norm = np.zeros(values.shape, np.uint8)
    norm[good] = np.clip(values[good] / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)
    out = cv.applyColorMap(norm, cv.COLORMAP_INFERNO)
    out[~good] = 0
    return out


def _compute(image):
    return JG.analyse(image), JG.votes(image)


class GridWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(self.tr(v), k)
        self.summary = QLabel(self.tr("Counting DCT zeros on all 64 grid origins..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        self.viewer = ImageViewer(image, image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)
        self.result = None
        self.view_combo.currentIndexChanged.connect(self.render)
        self.worker = Worker(_compute, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.result = result
        self.render()

    def render(self):
        if self.result is None:
            return
        g, votes = self.result
        shape = self.image.shape[:2]
        view = self.view_combo.currentData()
        if view == "votes":
            # one colour per origin, the main grid dark gray, no vote black
            hues = np.zeros((65, 3), np.uint8)
            hsv = np.stack([np.arange(64) * 180 // 64, np.full(64, 255), np.full(64, 230)], 1).astype(np.uint8)
            hues[1:] = cv.cvtColor(hsv[None], cv.COLOR_HSV2BGR)[0]
            if g.main >= 0:
                hues[g.main + 1] = (60, 60, 60)
            out = hues[votes.astype(np.int16) + 1]
        elif not g.present:
            out = np.zeros((*shape, 3), np.uint8)
        elif view == "foreign":
            values = np.where(np.isfinite(g.local_share), (g.foreign >= 0).astype(float), np.nan)
            out = _heat(JG.expand(values, shape, g), 1.0)
        else:
            lack = np.clip(1 - g.relative, 0, 1)
            lack[g.foreign >= 0] = 1
            out = _heat(JG.expand(lack, shape, g), 1.0)
        self.viewer.update_processed(out)
        self.summary.setText(
            g.summary()
            + "<br><i>Black windows have too few votes (flat or saturated areas). A final JPEG save on the same grid "
            "gives every region that grid again, so a clean map after a JPEG save proves little; a lossless file (PNG, "
            "TIFF) keeps the evidence. Test a suspicious area with Region Test (detector: JPEG Grid Map).</i>"
        )
        self.info_message.emit("JPEG grid map updated")
