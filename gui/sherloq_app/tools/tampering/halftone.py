"""Halftone Screen: content without (or with another) print screen in a scan of printed matter."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from gui.sherloq_app.core import halftone as HT
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "marks": "Marked regions (red: no screen, magenta: another screen or periodic pattern)",
    "strength": "Screen strength (bright = strong screen)",
    "residual": "Strength against the page's typical for that tone (blue = weaker)",
    "spectrum": "Mean spectrum with the screen's peaks",
}


def read_dpi(filename: str) -> float | None:
    try:
        from PIL import Image

        with Image.open(filename) as im:
            dpi = im.info.get("dpi")
        if dpi and float(dpi[0]) > 72:
            return float(dpi[0])
    except Exception:
        pass
    return None


class HalftoneWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.dpi = read_dpi(filename) if filename else None
        self.result = None
        self.worker = None
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(self.tr(v), k)
        self.view_combo.currentIndexChanged.connect(self.render)
        self.run_button = QPushButton(self.tr("Analyse"))
        self.run_button.clicked.connect(self.start)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addWidget(self.run_button)
        top.addStretch()
        self.viewer = ImageViewer(image, image)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer, 1)
        layout.addWidget(self.summary)
        self.start()

    def start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.run_button.setEnabled(False)
        self.summary.setText(self.tr("Measuring the print screen in every block..."))
        self.worker = Worker(HT.analyse, self.image, self.dpi)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(self.failed)
        keep_alive(self.worker)
        self.worker.start()

    def failed(self, message):
        self.run_button.setEnabled(True)
        self.summary.setText(f"<b>Error:</b> {message}")

    def finished(self, result):
        self.run_button.setEnabled(True)
        self.result = result
        self.render()

    def _block_map(self, values: np.ndarray, lo: float, hi: float, cmap: int, valid: np.ndarray) -> np.ndarray:
        h, w = self.image.shape[:2]
        norm = np.clip((values - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        col = cv.applyColorMap(norm, cmap)
        col[~valid] = (128, 128, 128)
        ny, nx = values.shape
        # each block's centre half (blocks overlap by half)
        big = cv.resize(col, (nx * HT.STEP, ny * HT.STEP), interpolation=cv.INTER_NEAREST)
        out = np.full((h, w, 3), 128, np.uint8)
        o = (HT.BLOCK - HT.STEP) // 2
        hh, ww = min(big.shape[0], h - o), min(big.shape[1], w - o)
        out[o : o + hh, o : o + ww] = big[:hh, :ww]
        base = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
        return cv.addWeighted(out, 0.6, base, 0.4, 0)

    def render(self):
        res = self.result
        if res is None:
            return
        view = self.view_combo.currentData()
        base = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
        valid = res.checkable if res.checkable is not None else np.zeros(res.cover.shape, bool)
        if not res.found or res.strength.size == 0:
            out = base
        elif view == "strength":
            hi = float(np.percentile(res.strength[valid], 95)) if valid.any() else 1.0
            out = self._block_map(res.strength, 0, hi, cv.COLORMAP_INFERNO, valid)
        elif view == "residual":
            out = self._block_map(res.strength - res.expected, -15, 15, cv.COLORMAP_JET, valid)
        elif view == "spectrum":
            out = self._spectrum()
        else:
            out = (base.astype(np.float32) * 0.6 + 255 * 0.4).astype(np.uint8)
            thick = max(2, round(max(out.shape[:2]) / 800))
            for sel, colour in ((res.missing, (0, 0, 255)), (res.foreign, (255, 0, 255))):
                m = np.zeros(res.shape, np.uint8)
                for by, bx in zip(*np.nonzero(sel)):
                    m[by * HT.STEP : by * HT.STEP + HT.BLOCK, bx * HT.STEP : bx * HT.STEP + HT.BLOCK] = 255
                contours, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                tint = out.copy()
                tint[m > 0] = colour
                out = cv.addWeighted(tint, 0.3, out, 0.7, 0)
                cv.drawContours(out, contours, -1, colour, thick)
        self.viewer.update_processed(out)
        text = res.summary()
        for note in res.notes:
            text += f"<br>{note}"
        text += (
            "<br><i>For scans of printed matter (magazines, newspapers, printed photos, brochures, colour copies). "
            "Paper white and solid ink carry no dots and are not checked. Regions pasted after scanning, retouched "
            "with smoothing tools or cut from another print are marked; a print made from an already edited file "
            "carries the screen everywhere and shows nothing. Solid ink next to paper (signs, logos, lettering) has no dots "
            "either and can be marked. Reduce no further than the dots remain visible.</i>"
        )
        self.summary.setText(text)
        self.info_message.emit("Halftone screen updated")

    def _spectrum(self) -> np.ndarray:
        g = HT._gray(self.image)
        h, w = g.shape
        window = np.outer(np.hanning(HT.BLOCK), np.hanning(HT.BLOCK)).astype(np.float32)
        ny, nx = (h - HT.BLOCK) // HT.STEP + 1, (w - HT.BLOCK) // HT.STEP + 1
        acc = np.zeros((HT.BLOCK, HT.BLOCK))
        for r0, r1 in HT._chunks(ny):
            acc += HT._block_spectra(g, window, r0, r1, nx).sum((0, 1))
        log = np.log10(acc + 1e-9)
        lo, hi = np.percentile(log, 5), log.max()
        img = cv.applyColorMap(np.clip((log - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), cv.COLORMAP_VIRIDIS)
        z = 8
        img = cv.resize(img, None, fx=z, fy=z, interpolation=cv.INTER_NEAREST)
        c = HT.BLOCK // 2
        for p in self.result.peaks:
            for sy, sx in ((p.fy, p.fx), (-p.fy, -p.fx)):
                cv.circle(img, ((c + sx) * z + z // 2, (c + sy) * z + z // 2), z * 2, (0, 0, 255), 2)
        return img
