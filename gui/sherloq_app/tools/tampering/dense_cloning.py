"""Dense Copy-Move: every pixel matched, clones found as smooth offset fields."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout

from gui.sherloq_app.core import copymove as CM
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

VIEWS = {
    "regions": "Copied regions (pairs share a colour, self-matching grey)",
    "field": "Offset field (hue = direction, brightness = distance)",
    "error": "Affine fitting error (dark = smooth field)",
}
SIZES = {"1 megapixel": 1_000_000, "1.5 megapixels": 1_500_000, "3 megapixels": 3_000_000, "Full size (slow)": 0}

_PALETTE = np.array(
    [(66, 135, 245), (245, 130, 48), (60, 180, 75), (230, 25, 75), (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60)],
    np.uint8,
)[:, ::-1]  # RGB to BGR


def _compute(image, work, shift):
    return CM.analyse(image, work_pixels=work or None, min_shift=shift)


class DenseCloningWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.view_combo = QComboBox()
        for k, v in VIEWS.items():
            self.view_combo.addItem(self.tr(v), k)
        self.size_combo = QComboBox()
        for k, v in SIZES.items():
            self.size_combo.addItem(self.tr(k), v)
        self.size_combo.setCurrentIndex(1)
        self.size_combo.setToolTip(self.tr("Images are reduced to this size first: larger finds smaller clones but is slower"))
        self.shift_spin = QSpinBox()
        self.shift_spin.setRange(10, 500)
        self.shift_spin.setValue(CM.MIN_SHIFT)
        self.shift_spin.setSuffix(" px")
        self.shift_spin.setToolTip(self.tr("Smallest distance between a region and its copy (at the analysed size)"))
        self.run_button = QPushButton(self.tr("Analyse"))
        self.summary = QLabel(self.tr("Matching every pixel against the whole image..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addWidget(QLabel(self.tr("Size:")))
        top.addWidget(self.size_combo)
        top.addWidget(QLabel(self.tr("Min shift:")))
        top.addWidget(self.shift_spin)
        top.addWidget(self.run_button)
        top.addStretch()
        self.viewer = ImageViewer(image, image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)
        self.result = None
        self.worker = None
        self.view_combo.currentIndexChanged.connect(self.render)
        self.run_button.clicked.connect(self.start)
        self.start()

    def start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.run_button.setEnabled(False)
        self.summary.setText(self.tr("Matching every pixel against the whole image..."))
        self.worker = Worker(_compute, self.image, self.size_combo.currentData(), self.shift_spin.value())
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

    def _regions(self, cm):
        base = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
        out = (base.astype(np.float32) * 0.45).astype(np.uint8)
        labels = cm.label_image()
        colour = {}
        for p in cm.pairs:
            key = tuple(sorted((p.region, p.partner)))
            colour.setdefault(key, _PALETTE[len(colour) % len(_PALETTE)])
        for p in cm.pairs:
            sel = labels == p.region
            c = colour[tuple(sorted((p.region, p.partner)))].astype(np.float32)
            if p.self_match:  # repeating pattern: grey hatch rather than colour
                c = np.array([150, 150, 150], np.float32)
            out[sel] = (base[sel].astype(np.float32) * 0.5 + c * 0.5).astype(np.uint8)
        thick = max(2, round(max(out.shape[:2]) / 600))
        for p in cm.pairs:
            c = (150, 150, 150) if p.self_match else tuple(int(v) for v in colour[tuple(sorted((p.region, p.partner)))])
            x, y, w, h = p.box
            cv.rectangle(out, (x, y), (x + w, y + h), c, thick)
            cv.putText(out, str(p.region), (x + 4, y + 8 * thick + 4), cv.FONT_HERSHEY_SIMPLEX, thick / 3, (255, 255, 255), thick)
            if p.partner != p.region:
                q = next((o for o in cm.pairs if o.region == p.partner), None)
                if q is not None and p.region < q.region:
                    a = (x + w // 2, y + h // 2)
                    b = (q.box[0] + q.box[2] // 2, q.box[1] + q.box[3] // 2)
                    cv.line(out, a, b, c, thick, cv.LINE_AA)
        return out

    def render(self):
        cm = self.result
        if cm is None:
            return
        view = self.view_combo.currentData()
        h, w = cm.shape
        if view == "field":
            mag = np.hypot(cm.oy, cm.ox).astype(np.float32)
            ang = (np.degrees(np.arctan2(cm.oy, cm.ox)) % 360 / 2).astype(np.uint8)
            top = np.percentile(mag, 99) if mag.size else 1
            val = np.clip(mag / max(top, 1) * 255, 0, 255).astype(np.uint8)
            val[~cm.valid] = 0
            hsv = np.stack([ang, np.full_like(ang, 220), val], -1)
            out = cv.resize(cv.cvtColor(hsv, cv.COLOR_HSV2BGR), (w, h), interpolation=cv.INTER_NEAREST)
        elif view == "error":
            e = np.log1p(cm.error).astype(np.float32)
            norm = np.clip(e / max(np.log1p(CM.EPS) * 4, 1e-6) * 255, 0, 255).astype(np.uint8)
            norm[~cm.valid] = 255
            out = cv.resize(cv.applyColorMap(norm, cv.COLORMAP_VIRIDIS), (w, h), interpolation=cv.INTER_NEAREST)
        else:
            out = self._regions(cm)
        self.viewer.update_processed(out)
        self.summary.setText(
            cm.summary()
            + "<br><i>Both the copy and its source are marked; nothing tells which is which. Repeated structures "
            "(tiles, windows, fences, text, patterns) are genuine duplicates and match too. Clones resized by more "
            "than about 5% are missed; flat areas (sky, walls) cannot be matched. Keypoint based Copy-Move Forgery "
            "finds resized clones; this tool finds small, smooth and rotated ones.</i>"
        )
        self.info_message.emit("Dense copy-move updated")
