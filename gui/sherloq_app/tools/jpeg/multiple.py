"""Multiple Compression: aligned double JPEG compression and where it is missing.

Recompressing a JPEG on the same 8x8 grid leaves a periodic pattern in the
histograms of the DCT coefficients. The tool estimates the first compression
quality from that pattern and maps the blocks that do not follow it: regions
pasted in after the first compression (or never compressed twice). The math
lives in ``gui.sherloq_app.core.dq``.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout

from gui.sherloq_app.core import dq
from gui.sherloq_app.core.jpeg import file_tables, get_tables, quality_from_pixels
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer


def render(block_map: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    big = dq.expand(block_map, shape)
    return cv.applyColorMap((np.clip(big, 0, 1) * 255).astype(np.uint8), cv.COLORMAP_JET)


class MultipleWidget(ToolWidget):
    def __init__(self, image, filename=None, parent=None):
        super().__init__(parent)
        self.image = image
        tables = file_tables(filename) if filename else None
        if tables:
            luma, source = tables[0], "the file's quantization table"
        else:
            q, _ = quality_from_pixels(image)
            luma = get_tables(q)[:, :, 0] if q is not None else None
            source = f"libjpeg's table at the estimated quality {q}" if q is not None else ""
        self.result = None
        label = QLabel()
        label.setWordWrap(True)
        label.setTextFormat(Qt.RichText)
        layout = QVBoxLayout(self)
        if luma is None:
            label.setText("<b>No JPEG compression found</b>: the double compression test needs a JPEG.")
            layout.addWidget(label)
            return
        self.result = res = dq.analyse(image, luma)
        if res.detected:
            lo, hi = res.quality_range
            qtext = f"{lo}" if lo == hi else f"{lo} to {hi}"
            text = (
                f"<b style='color:#d00'>Aligned double compression found</b> in {res.traced} of {len(res.fits)} DCT "
                f"frequencies (libjpeg table fit explains {100 * res.gain:.0f}% of the single compression misfit): "
                f"the image was a JPEG at about quality <b>{qtext}</b> before its last save"
                + (
                    ""
                    if res.gain >= 0.75 * res.ceiling
                    else " (the first tables fit libjpeg's poorly; likely camera or editor tables, so the quality is approximate)"
                )
                + ". <br>Map: red blocks lack the double compression pattern (pasted in after the first compression, "
                "or flat areas where the test has no data); blue blocks follow it."
            )
            processed = render(res.block_map, image.shape[:2])
            self.info_message.emit(f"Multiple compression: first quality about {qtext}")
        else:
            text = (
                "<b>No aligned double compression found.</b> Either the image was compressed once, or the earlier "
                "compression was at a higher quality than the last one, or the image was cropped or resized in "
                "between (see Processing History)."
            )
            processed = np.full_like(image, 128)
        label.setText(text + f"<br><i>Last quantization step from {source}.</i>")
        layout.addWidget(ImageViewer(image, processed, "Blocks compressed only once (red)"))
        layout.addWidget(label)
