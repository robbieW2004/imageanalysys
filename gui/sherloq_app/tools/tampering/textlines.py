"""Text Lines: words that do not sit right in their line (documents)."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QListWidget, QPushButton, QSplitter, QVBoxLayout, QWidget

from gui.sherloq_app.core import textlines as TL
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

COLOURS = {"none": "Flags only", **{f: f"Colour words by {TL.LABELS[f]}" for f in TL.FEATURES}}


class TextLinesWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.result = None
        self.worker = None
        self.flags: list[int] = []

        self.colour_combo = QComboBox()
        for k, v in COLOURS.items():
            self.colour_combo.addItem(self.tr(v), k)
        self.colour_combo.setToolTip(self.tr("Blue: below the page's typical deviation, red: at the flag level or beyond"))
        self.colour_combo.currentIndexChanged.connect(lambda: self.render())
        self.k_spin = QDoubleSpinBox()
        self.k_spin.setRange(3.0, 15.0)
        self.k_spin.setSingleStep(0.5)
        self.k_spin.setValue(TL.K)
        self.k_spin.setSuffix(self.tr(" sd"))
        self.k_spin.setToolTip(self.tr("Flag words deviating by more than this many robust standard deviations of the page"))
        self.k_spin.valueChanged.connect(self._refresh)
        self.run_button = QPushButton(self.tr("Analyse"))
        self.run_button.clicked.connect(self.start)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.colour_combo)
        top.addWidget(QLabel(self.tr("Threshold:")))
        top.addWidget(self.k_spin)
        top.addWidget(self.run_button)
        top.addStretch()

        self.viewer = ImageViewer(image, image)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(lambda row: self.render(row))
        side = QWidget()
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.addWidget(QLabel(self.tr("Words that stand out:")))
        side_lay.addWidget(self.list)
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
        self.summary.setText(self.tr("Finding text lines and measuring every word..."))
        self.worker = Worker(TL.analyse, self.image)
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
        self._refresh()

    def _refresh(self):
        res = self.result
        if res is None:
            return
        k = self.k_spin.value()
        self.flags = res.flags(k)
        self.list.blockSignals(True)
        self.list.clear()
        for i in self.flags:
            w = res.words[i]
            self.list.addItem(f"({w.box[0]}, {w.box[1]}): " + "; ".join(w.reasons(k)))
        self.list.blockSignals(False)
        self.render()

    def render(self, selected: int = -1):
        res = self.result
        if res is None:
            return
        k = self.k_spin.value()
        base = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
        out = (base.astype(np.float32) * 0.55 + 255 * 0.45).astype(np.uint8)
        thick = max(1, round(max(out.shape[:2]) / 1500))
        for line in res.lines:
            xs = [res.chars[i].box[0] for i in line.chars] + [res.chars[i].box[0] + res.chars[i].box[2] for i in line.chars]
            x = np.linspace(min(xs), max(xs), 24)
            y = np.polyval(line.fit, x - line.x0)
            pts = np.round(np.stack([x, y], 1)).astype(np.int32)
            cv.polylines(out, [pts], False, (60, 170, 60), thick, cv.LINE_AA)
        feature = self.colour_combo.currentData()
        if feature != "none":
            overlay = out.copy()
            for w in res.words:
                if feature not in w.scores or not w.values:
                    continue
                t = float(np.clip(abs(w.scores[feature]) / k, 0, 1))
                colour = (int(255 * (1 - t)), int(80 * (1 - t)), int(255 * t))  # blue to red (BGR)
                x, y, ww, h = w.box
                cv.rectangle(overlay, (x - 1, y - 1), (x + ww, y + h), colour, -1)
            out = cv.addWeighted(overlay, 0.35, out, 0.65, 0)
        for n, i in enumerate(self.flags):
            x, y, ww, h = res.words[i].box
            colour = (0, 0, 255) if n == selected else (0, 0, 200)
            t = thick * 3 if n == selected else thick * 2
            cv.rectangle(out, (x - 3, y - 3), (x + ww + 2, y + h + 2), colour, t)
        self.viewer.update_processed(out)
        text = res.summary(k)
        for note in res.notes:
            text += f"<br>{note}"
        text += (
            "<br><i>For scans and photos of printed documents. Each word is compared with its neighbours: a changed "
            "word placed off the baseline, tilted, or printed with other ink or blur stands out. Words printed in "
            "another run (stamps, handwriting, form fields filled in later) and symbols that do not sit on the "
            "baseline (bullets, dashes, quotes) stand out genuinely. Text in other directions is ignored.</i>"
        )
        self.summary.setText(text)
        self.info_message.emit("Text lines updated")
