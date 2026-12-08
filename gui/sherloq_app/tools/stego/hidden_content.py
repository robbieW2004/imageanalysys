"""Hidden Content: picture content that is stored but not visible.

Views that make near identical colours, colour under transparent pixels,
duplicate palette entries and PNG rows below the declared height visible,
with an automatic check for each."""

from __future__ import annotations

import os

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from gui.sherloq_app.core import stego_visual as SV
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


def _analyse(filename, image):
    src = SV.load(filename, image)
    report = SV.analyse(src)
    full = None
    if filename and os.path.exists(filename):
        from gui.sherloq_app.core import stego_file as SF

        with open(filename, "rb") as f:
            data = f.read()
        if data.startswith(b"\x89PNG"):
            fr = SF.analyse_bytes(data)
            if fr.extra_rows:
                im = SF.png_full_height(data, fr.extra_rows)
                full = cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR)
                report.findings.append(
                    f"<b>{fr.extra_rows:,} rows hidden below the declared height</b>: see the 'Full height' view."
                )
    return src, report, full


class HiddenContentWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.view_combo = QComboBox()
        self.seed = 0
        self.reseed_button = QPushButton(self.tr("New colours"))
        self.reseed_button.setToolTip(self.tr("Draw another random colour map"))
        self.summary = QLabel(self.tr("Analysing..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addWidget(self.reseed_button)
        top.addStretch()
        self.viewer = ImageViewer(image, image)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)
        self.result = None
        self.view_combo.currentIndexChanged.connect(self.render)
        self.reseed_button.clicked.connect(self.reseed)
        self.worker = Worker(_analyse, filename, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.result = result
        src, report, full = result
        views = [("all", "Random colour map: every exact colour"), ("red", "Random colour map: red"),
                 ("green", "Random colour map: green"), ("blue", "Random colour map: blue")]
        if src.alpha is not None:
            views += [("alpha", "Random colour map: alpha"), ("under", "Ignore transparency")]
        if src.index is not None:
            views.append(("index", "Random colour map: palette index"))
        views += [("amplified", "Amplified small differences"), ("equalized", "Equalized channels")]
        if full is not None:
            views.insert(0, ("full", "Full height (hidden rows)"))
        self.view_combo.blockSignals(True)
        for key, label in views:
            self.view_combo.addItem(self.tr(label), key)
        self.view_combo.blockSignals(False)
        self.render()

    def reseed(self):
        self.seed += 1
        self.render()

    def render(self):
        if self.result is None:
            return
        src, report, full = self.result
        view = self.view_combo.currentData()
        if view == "full":
            out = full
        elif view == "under":
            out = SV.under_alpha(src)
        elif view == "amplified":
            out = cv.cvtColor(SV.amplified(src), cv.COLOR_GRAY2BGR)
        elif view == "equalized":
            out = SV.equalized(src)
        else:
            out = SV.random_colors(src, view, self.seed)
        if report.faint_boxes and view not in ("full",):
            out = out.copy()
            for x, y, w, h in report.faint_boxes:
                cv.rectangle(out, (x - 2, y - 2), (x + w + 1, y + h + 1), (0, 255, 255), 1)
        if out.shape[:2] != self.viewer.original.shape[:2]:
            # the full height image is taller than the declared one
            base = np.zeros_like(out)
            base[: self.image.shape[0], : self.image.shape[1]] = self.image if self.image.ndim == 3 else cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
            self.viewer.update_original(base)
        elif self.viewer.original is not self.image:
            self.viewer.update_original(self.image)
        self.viewer.update_processed(out)
        self.summary.setText(
            report.summary()
            + "<br><i>Yellow boxes mark faint marks found automatically. In a random colour map, regions of one exact "
            "value are one colour, so anything drawn even one level off stands out.</i>"
        )
        self.info_message.emit("Hidden content view updated")
