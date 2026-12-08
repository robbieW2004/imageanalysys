"""Spectral Fingerprint: periodic patterns in the noise residual.

Image generators, upscaling and block coding leave periodic patterns in the
noise that camera sensors do not. The tool averages the power spectrum of
the noise residual over many tiles, lists its peaks (separating those on the
8 pixel grid, which JPEG also explains) and maps where in the image the
energy at those frequencies sits, which can show a generated fill inside a
camera photo."""

from __future__ import annotations

import os

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout

from gui.sherloq_app.core import spectrum as SP
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "local": "Where the peak frequencies sit (local excess)",
    "white": "Residual spectrum, background removed",
    "log": "Residual spectrum (log power)",
}


class SpectrumWorker(QThread):
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, filename):
        super().__init__()
        self.image, self.filename = image, filename

    def run(self):
        try:
            from gui.sherloq_app.core.jpeg import quality_from_pixels

            s = SP.analyse(self.image)
            local = SP.local_map(self.image, s)
            jpeg = os.path.splitext(self.filename or "")[1].lower() in (".jpg", ".jpeg", ".jfif")
            history = True if jpeg else quality_from_pixels(self.image)[0] is not None
            self.result_ready.emit((s, local, history))
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"{type(e).__name__}: {e}")


class SpectrumWidget(ToolWidget):
    def __init__(self, image, filename=None, parent=None):
        super().__init__(parent)
        self.image = image
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(v, k)
        self.summary = QLabel("Computing the residual spectrum...")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        self.result = None
        self.viewer = ImageViewer(self.image, self.image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)
        self.view_combo.currentIndexChanged.connect(self.render)
        self.worker = SpectrumWorker(image, filename)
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
        s, local, history = self.result
        view = self.view_combo.currentData()
        if view == "local":
            full = SP.expand(local, self.image.shape[:2])
            good = np.isfinite(full)
            top = float(np.percentile(full[good], 99.5)) if good.any() else 1.0
            norm = np.zeros(full.shape, np.uint8)
            norm[good] = np.clip(full[good] / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)
            out = cv.applyColorMap(norm, cv.COLORMAP_INFERNO)
            out[~good] = 0
        else:
            out = SP.render_spectrum(s.whitened if view == "white" else s.log_power, top=4.0 if view == "white" else None)
            # the viewer pairs it with the image: centre the square spectrum on an image sized canvas
            canvas = np.zeros_like(self.image) if self.image.ndim == 3 else np.zeros((*self.image.shape, 3), np.uint8)
            h, w = canvas.shape[:2]
            size = min(h, w)
            spec = cv.resize(out, (size, size), interpolation=cv.INTER_NEAREST)
            y0, x0 = (h - size) // 2, (w - size) // 2
            canvas[y0 : y0 + size, x0 : x0 + size] = spec
            out = canvas
        self.viewer.update_processed(out)
        basis = "its peak frequencies" if s.peaks else "the 8 pixel grid frequencies (no peak in the whole image)"
        self.summary.setText(
            s.summary(history)
            + f"<br><i>The local map measures {basis}, tile by tile, against a flat spectrum (1 = no excess). "
            "Periodic textures in the scene (fabric, screens, halftone print) also make peaks. "
            "Test a suspicious area with Region Test (detector: Spectral Fingerprint).</i>"
        )
        self.info_message.emit("Spectral fingerprint updated")
