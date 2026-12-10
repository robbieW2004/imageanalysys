"""Embedded Media: every picture, depth map and clip stored in the file,
each compared with the main picture."""

from __future__ import annotations

import os

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import embedded as EM
from gui.sherloq_app.core.utility import exiftool_exe
from gui.sherloq_app.tools.stego.common import esc, save_bytes
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

VERDICT_COLORS = {
    "same, regions differ": QColor(255, 80, 80, 110),
    "crop, regions differ": QColor(255, 80, 80, 110),
    "crop": QColor(255, 200, 80, 90),
}
VIEWS = ["Embedded picture", "Changes on the main picture", "Video frames"]


class EmbeddedWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.image = image
        self.items: list[EM.Item] = []
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([self.tr("Found in"), self.tr("Content"), self.tr("Against the main picture")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.view = QComboBox()
        self.view.addItems([self.tr(v) for v in VIEWS])
        self.save_button = QPushButton(self.tr("Save selected..."))
        self.save_button.setEnabled(False)
        self.viewer = ImageViewer(image, image)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.table)
        lv.addWidget(self.detail)
        row = QHBoxLayout()
        row.addWidget(QLabel(self.tr("Show:")))
        row.addWidget(self.view)
        row.addWidget(self.save_button)
        row.addStretch()
        lv.addLayout(row)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.viewer)
        split.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(split, 1)

        self.table.itemSelectionChanged.connect(self.selected)
        self.view.currentIndexChanged.connect(self.selected)
        self.save_button.clicked.connect(self.save)
        if not filename or not os.path.exists(filename):
            self.summary.setText("<b>No file to analyse</b> (the image was not loaded from a file).")
            return
        self.items = EM.analyse(filename, image, exiftool_exe())
        self.fill()

    def fill(self):
        n = len(self.items)
        flagged = [it for it in self.items if it.comparison and it.comparison.verdict in VERDICT_COLORS]
        if not n:
            head = "<b>Nothing embedded</b>: no thumbnail, preview, depth map or clip besides the main image."
        elif flagged:
            head = (f"<b>{len(flagged)} of {n} embedded pictures disagree with the main picture</b>: the main image "
                    "was cropped or retouched after they were stored, and they may show what was there before.")
        else:
            head = f"<b>{n} embedded item(s)</b>; every embedded picture shows the main picture as it is."
        if not exiftool_exe():
            head += " <i>ExifTool was not found: only data appended after the image was searched.</i>"
        self.summary.setText(head)
        self.table.setRowCount(n)
        for r, it in enumerate(self.items):
            c = it.comparison
            verdict = c.verdict if c else ("video" if it.frames else "not a picture")
            where = it.source + (f" (offset {it.offset:,})" if it.offset is not None and "byte" not in it.source else "")
            values = [where, it.label, verdict]
            for col, v in enumerate(values):
                cell = QTableWidgetItem(v)
                cell.setToolTip(v)
                if c and c.verdict in VERDICT_COLORS:
                    cell.setBackground(QBrush(VERDICT_COLORS[c.verdict]))
                self.table.setItem(r, col, cell)
        self.table.resizeColumnsToContents()
        if n:
            self.table.selectRow(0)
        self.info_message.emit(f"Embedded media: {n} item(s)")

    def current(self) -> EM.Item | None:
        rows = self.table.selectionModel().selectedRows()
        return self.items[rows[0].row()] if rows else None

    def selected(self):
        it = self.current()
        self.save_button.setEnabled(it is not None)
        if it is None:
            return
        c = it.comparison
        text = [f"<b>{esc(it.source)}</b>: {esc(it.label)}"]
        if c:
            text.append(f"{esc(c.verdict.capitalize())} (similarity {c.similarity:.2f}): {esc(c.detail)}.")
        if it.frames:
            text.append(f"Video: {len(it.frames)} frames shown (first, middle, last).")
        if it.note:
            text.append(esc(it.note))
        self.detail.setText("<br>".join(text))
        self.viewer.update_processed(self.render(it, self.view.currentIndex()))

    def render(self, it: EM.Item, mode: int) -> np.ndarray:
        h, w = self.image.shape[:2]
        if mode == 2 and it.frames:
            frames = [cv.resize(f, (max(1, round(f.shape[1] * h / f.shape[0])), h)) for f in it.frames]
            strip = np.hstack(frames)
            return cv.resize(strip, (w, max(1, round(strip.shape[0] * w / strip.shape[1]))))
        if mode == 1 and it.comparison is not None and it.comparison.diff is not None:
            out = (self.image[:, :, :3] * 0.5).astype(np.uint8) if self.image.ndim == 3 else cv.cvtColor(self.image // 2, cv.COLOR_GRAY2BGR)
            heat = cv.applyColorMap((it.comparison.diff * 255).astype(np.uint8), cv.COLORMAP_INFERNO)
            mask = it.comparison.diff > 0
            out[mask] = heat[mask]
            return out
        img = it.image
        if img is None:
            return np.full((h, w, 3), 64, np.uint8)
        img = img if img.ndim == 3 else cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        c = it.comparison
        if c is not None and c.box is not None:
            img, _ = EM.trim_bars(img)
            img = np.ascontiguousarray(np.rot90(img, c.rotation))
            x, y, bw, bh = c.box
            cv.rectangle(img, (x, y), (x + bw, y + bh), (0, 0, 255), max(1, img.shape[1] // 300))
        s = min(w / img.shape[1], h / img.shape[0])
        return cv.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv.INTER_CUBIC)

    def save(self):
        it = self.current()
        if it is None:
            return
        base = os.path.splitext(os.path.basename(self.filename))[0]
        name = it.source.replace(" ", "_").replace("/", "_")[:40]
        path = save_bytes(self, it.data, f"{base}_{name}.{it.extension}")
        if path:
            self.info_message.emit(f"Saved {len(it.data):,} bytes to {esc(path)}")
