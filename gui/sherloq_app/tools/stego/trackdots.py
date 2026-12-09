"""Printer Tracking Dots: the yellow dot code colour laser printers hide on every page.

Shows the yellow evidence (dots invisible on the print become visible), the
detected dots on their lattice, the folded repeating tile, and the decoded
Xerox DocuColor fields when the tile reads as that pattern."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QVBoxLayout

from gui.sherloq_app.core import trackdots as TD
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.tools.tampering.halftone import read_dpi
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer

CELL = 28


def window_mask(res: TD.TrackingDots) -> np.ndarray | None:
    """Cells of the tile in the decoded 8 x 15 window, in the tile's own orientation."""
    if res.window is None or res.tile is None:
        return None
    r0, c0, rot, flip = res.window
    h, w = res.tile.shape
    shape = (h, w) if rot % 2 == 0 else (w, h)
    tt = np.zeros(shape, np.uint8)
    for dy in range(8):
        for dx in range(15):
            tt[(r0 + dy) % shape[0], (c0 + dx) % shape[1]] = 1
    back = np.rot90(tt, -rot)
    return (back[:, ::-1] if flip else back) > 0


def tile_view(res: TD.TrackingDots) -> np.ndarray:
    """The folded tile: dot cells dark, gray by support, the decoded window framed."""
    t, sup = res.tile, res.support
    h, w = t.shape
    mask = window_mask(res)
    if mask is not None:  # roll the (cyclic) tile so the window sits in one piece at the top left
        for dy in range(h):
            for dx in range(w):
                m = np.roll(np.roll(mask, -dy, 0), -dx, 1)
                ys, xs = np.nonzero(m)
                if ys.min() == 0 and xs.min() == 0 and (ys.max() + 1) * (xs.max() + 1) == m.sum():
                    t, sup, mask = np.roll(np.roll(t, -dy, 0), -dx, 1), np.roll(np.roll(sup, -dy, 0), -dx, 1), m
                    break
            else:
                continue
            break
    out = np.full((h * CELL, w * CELL, 3), 255, np.uint8)
    for y in range(h):
        for x in range(w):
            c = (y * CELL + CELL // 2, x * CELL + CELL // 2)
            shade = int(255 - 200 * sup[y, x])
            cv.circle(out, (c[1], c[0]), CELL // 3, (0, 160, 220) if t[y, x] else (shade, shade, shade), -1)
            cv.rectangle(out, (x * CELL, y * CELL), ((x + 1) * CELL - 1, (y + 1) * CELL - 1), (220, 220, 220), 1)
    if mask is not None:
        for y, x in zip(*np.nonzero(mask)):
            cv.rectangle(out, (x * CELL + 1, y * CELL + 1), ((x + 1) * CELL - 2, (y + 1) * CELL - 2), (0, 0, 255), 1)
    return out


def overlay(image: np.ndarray, res: TD.TrackingDots) -> np.ndarray:
    out = cv.cvtColor(res.yellow, cv.COLOR_GRAY2BGR)
    out = cv.addWeighted(out, 0.8, image[..., :3], 0.2, 0)
    for (x, y), ok in zip(res.dots.astype(int), res.on_lattice):
        cv.circle(out, (int(x), int(y)), 6, (0, 255, 0) if ok else (0, 0, 255), 1)
    return out


class TrackingDotsWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.result = None
        self.dpi_spin = QDoubleSpinBox()
        self.dpi_spin.setRange(0, 4800)
        self.dpi_spin.setDecimals(0)
        self.dpi_spin.setSpecialValueText(self.tr("unknown"))
        self.dpi_spin.setSuffix(" dpi")
        self.dpi_spin.setValue(read_dpi(filename) or 0)
        self.dpi_spin.setToolTip(self.tr("Scan resolution: sets the expected dot size; unknown assumes 600 dpi"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([self.tr("Yellow evidence"), self.tr("Dots on the lattice"), self.tr("Folded tile")])
        self.summary = QLabel(self.tr("Looking for yellow dots..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.viewer = ImageViewer(image, image)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Resolution:")))
        top.addWidget(self.dpi_spin)
        top.addWidget(QLabel(self.tr("View:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer, 1)
        layout.addWidget(self.summary)
        self.dpi_spin.editingFinished.connect(self.compute)
        self.view_combo.currentIndexChanged.connect(self.show_view)
        self.worker = None
        self.compute()

    def compute(self):
        if self.worker is not None and self.worker.isRunning():
            return
        self.summary.setText(self.tr("Looking for yellow dots..."))
        dpi = self.dpi_spin.value() or None
        self.worker = Worker(TD.analyse, self.image, dpi)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, res):
        self.result = res
        self.summary.setText(
            res.summary()
            + "<br><i>Yellow evidence: (R + G) / 2 - B above the paper background, so faint yellow dots show white. "
            "Green circles: dots on the lattice; red: other yellow specks. The tile holds every repeat folded together "
            "(blue: dot in most repeats); a red frame marks the decoded DocuColor window.</i>"
        )
        self.show_view()
        self.info_message.emit("Tracking dot analysis done")

    def show_view(self):
        res = self.result
        if res is None:
            return
        v = self.view_combo.currentIndex()
        if v == 0:
            img = cv.cvtColor(res.yellow, cv.COLOR_GRAY2BGR)
        elif v == 1:
            img = overlay(self.image, res)
        else:
            if res.tile is None:
                img = np.full((CELL * 4, CELL * 8, 3), 255, np.uint8)
                cv.putText(img, "no tile", (10, CELL * 2), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv.LINE_AA)
            else:
                img = tile_view(res)
        self.viewer.update_original(img if v == 2 else self.image)
        self.viewer.update_processed(img)
