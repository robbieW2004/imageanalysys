"""Glyph Clones: characters copied within a scanned or photographed document."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QSplitter, QVBoxLayout, QWidget

from gui.sherloq_app.core import glyphs as GL
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

_PALETTE = [(48, 130, 245), (75, 180, 60), (75, 25, 230), (180, 30, 145), (240, 240, 70), (230, 50, 240), (60, 245, 210)]
ZOOM = 8


def _to_pixmap(img: np.ndarray) -> QPixmap:
    rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB) if img.ndim == 3 else cv.cvtColor(img, cv.COLOR_GRAY2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class GlyphsWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.result = None
        self.worker = None

        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 1.0)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(GL.THRESHOLD)
        self.threshold.setToolTip(
            self.tr("A pair is a clone when it differs by less than this share of the closest genuine repeats on the page")
        )
        self.run_button = QPushButton(self.tr("Analyse"))
        self.run_button.clicked.connect(self.start)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Threshold:")))
        top.addWidget(self.threshold)
        top.addWidget(self.run_button)
        top.addStretch()

        self.viewer = ImageViewer(image, image)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show_pair)
        self.compare = QLabel()
        self.compare.setAlignment(Qt.AlignCenter)
        self.compare.setMinimumHeight(120)
        self.compare.setToolTip(self.tr("Left: first character, middle: second, right: difference x4 (grey = 0)"))
        side = QWidget()
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.addWidget(QLabel(self.tr("Cloned pairs (most similar first):")))
        side_lay.addWidget(self.list)
        side_lay.addWidget(self.compare)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.viewer)
        split.addWidget(side)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        layout.addWidget(self.summary)
        self.start()

    def start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.run_button.setEnabled(False)
        self.summary.setText(self.tr("Comparing every character with every other one of its size..."))
        self.worker = Worker(GL.analyse, self.image, self.threshold.value())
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
        self.list.clear()
        for c in result.clones:
            a, b = result.glyphs[c.a].box, result.glyphs[c.b].box
            item = QListWidgetItem(f"{c.ratio:.2f}  ({a[0]}, {a[1]}) and ({b[0]}, {b[1]})")
            self.list.addItem(item)
        self.compare.clear()
        self.render()

    def render(self, selected: int = -1):
        res = self.result
        base = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
        out = (base.astype(np.float32) * 0.6 + 255 * 0.4).astype(np.uint8)
        thick = max(1, round(max(out.shape[:2]) / 1500))
        for g in res.glyphs:
            x, y, w, h = g.box
            cv.rectangle(out, (x - 1, y - 1), (x + w, y + h), (200, 200, 200), 1)
        member = {}
        for k, group in enumerate(res.groups()):
            for i in group:
                member[i] = _PALETTE[k % len(_PALETTE)]
        for n, c in enumerate(res.clones):
            col = (0, 0, 255) if n == selected else member[c.a]
            t = thick * 2 if n == selected else thick
            for i in (c.a, c.b):
                x, y, w, h = res.glyphs[i].box
                cv.rectangle(out, (x - 2, y - 2), (x + w + 1, y + h + 1), col, t)
            (xa, ya, wa, ha), (xb, yb, wb, hb) = res.glyphs[c.a].box, res.glyphs[c.b].box
            cv.line(out, (xa + wa // 2, ya + ha // 2), (xb + wb // 2, yb + hb // 2), col, t, cv.LINE_AA)
        self.viewer.update_processed(out)
        text = res.summary()
        for note in res.notes:
            text += f"<br>{note}"
        text += (
            "<br><i>Only for scans and camera photos of paper: born-digital pages repeat characters exactly. Both the "
            "source and the copy are marked. Strong recompression after the edit and characters pasted from another "
            "document are missed; logos, stamps and repeated rules can match genuinely.</i>"
        )
        self.summary.setText(text)
        self.info_message.emit("Glyph clones updated")

    def _show_pair(self, row: int):
        if self.result is None or row < 0 or row >= len(self.result.clones):
            return
        c = self.result.clones[row]
        gray = cv.cvtColor(self.image, cv.COLOR_BGR2GRAY) if self.image.ndim == 3 else self.image
        xa, ya, wa, ha = self.result.glyphs[c.a].box
        xb, yb, wb, hb = self.result.glyphs[c.b].box
        h, w = min(ha, hb) + 2 * GL.PAD, min(wa, wb) + 2 * GL.PAD
        padded = cv.copyMakeBorder(gray, 4, 4 + h, 4, 4 + w, cv.BORDER_REPLICATE).astype(np.float32)
        pa = padded[ya - GL.PAD + 4 : ya - GL.PAD + 4 + h, xa - GL.PAD + 4 : xa - GL.PAD + 4 + w]
        sx, sy = c.shift
        pb = padded[yb - GL.PAD + sy + 4 : yb - GL.PAD + sy + 4 + h, xb - GL.PAD + sx + 4 : xb - GL.PAD + sx + 4 + w]
        diff = np.clip(128 + 4 * ((pa - pa.mean()) - (pb - pb.mean())), 0, 255)
        gap = np.full((h, 2), 255, np.float32)
        strip = np.hstack([pa, gap, pb, gap, diff]).astype(np.uint8)
        zoom = max(1, min(ZOOM, 160 // h))
        strip = cv.resize(strip, None, fx=zoom, fy=zoom, interpolation=cv.INTER_NEAREST)
        self.compare.setPixmap(_to_pixmap(strip))
        self.render(row)
