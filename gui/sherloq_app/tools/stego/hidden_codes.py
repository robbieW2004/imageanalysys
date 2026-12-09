"""Hidden Codes: QR codes and barcodes hidden in bit planes, alpha,
palette parity or at low contrast, found and decoded."""

from __future__ import annotations

import html

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QListWidget, QSplitter, QVBoxLayout

from gui.sherloq_app.core import hidden_codes as H
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


def _load(filename, image):
    raw = cv.imread(filename, cv.IMREAD_UNCHANGED) if filename else None
    if raw is None or raw.ndim < 2:
        raw = image
    pal = H.palette_indices(filename) if filename else None
    return raw, pal, H.search(raw, pal)


def outlined(view: np.ndarray, code: H.Code) -> np.ndarray:
    out = cv.cvtColor(view, cv.COLOR_GRAY2BGR) if view.ndim == 2 else view.copy()
    pts = np.round(code.points).astype(np.int32).reshape(-1, 1, 2)
    thick = max(2, int(max(out.shape[:2]) / 400))
    cv.polylines(out, [pts], True, (0, 0, 255), thick)
    return out


class HiddenCodesWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.summary = QLabel(self.tr("Searching the image, bit planes, alpha and contrast views for codes..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self.show_code)
        self.viewer = ImageViewer(image, image)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.list)
        split.addWidget(self.viewer)
        split.setStretchFactor(1, 4)
        layout = QVBoxLayout(self)
        layout.addWidget(split, 1)
        layout.addWidget(self.summary)
        self.raw = self.pal = self.report = None
        self.worker = Worker(_load, filename, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {html.escape(m)}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.raw, self.pal, self.report = result
        r = self.report
        lines = [html.escape(s) for s in r.summary_lines()]
        head = (
            f"<b style='color:#d22'>{len(r.hidden)} hidden code{'s' if len(r.hidden) != 1 else ''} found.</b>"
            if r.hidden
            else "<b>No hidden code found.</b>"
        )
        self.summary.setText(
            head + "<br>" + "<br>".join(lines) + f"<br><i>Searched {len(r.views)} views. Codes added to textured "
            "areas at a few levels of contrast are usually missed.</i>"
        )
        for c in r.codes:
            self.list.addItem(f"{'HIDDEN' if c.hidden else 'visible'} {c.kind}: {c.text[:40]}")
        if r.codes:
            self.list.setCurrentRow(0)
        self.info_message.emit(f"Hidden codes: {len(r.hidden)} hidden, {len(r.codes)} total")

    def show_code(self, row):
        if self.report is None or not 0 <= row < len(self.report.codes):
            return
        code = self.report.codes[row]
        view = H.view_image(self.raw, code.view, self.pal)
        if view is None:
            return
        self.viewer.update_processed(outlined(view, code))
