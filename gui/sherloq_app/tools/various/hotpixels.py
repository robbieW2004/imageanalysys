"""Dead/Hot Pixels: find isolated sensor defects, repair them, and test
whether another photo shares them (same camera sensor)."""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

import cv2 as cv

from gui.sherloq_app.core import hotpixels as H
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

CHANNELS = ["blue", "green", "red", "luma"]


def _fmt_p(p: float) -> str:
    return "< 1e-15" if p < 1e-15 else f"{p:.2g}"


class HotPixelWidget(ToolWidget):
    def __init__(self, image, filename=None, parent=None):
        super().__init__(parent)
        self.image = image
        self.filename = filename
        self.defects: list[H.Defect] = []

        self.delta_spin = QDoubleSpinBox()
        self.delta_spin.setRange(4, 255)
        self.delta_spin.setValue(16)
        self.delta_spin.setSuffix(" levels")
        self.delta_spin.setToolTip("Minimum difference from the median of the 8 neighbours.")
        self.z_spin = QDoubleSpinBox()
        self.z_spin.setRange(1, 20)
        self.z_spin.setSingleStep(0.5)
        self.z_spin.setValue(2)
        self.z_spin.setToolTip("Minimum ratio to the largest deviation among the neighbours: higher rejects texture.")
        self.view_combo = QComboBox()
        self.view_combo.addItems(["Defects circled", "Repaired image", "Repair difference (x8)"])
        self.compare_button = QPushButton(self.tr("Compare with image..."))
        self.folder_button = QPushButton(self.tr("Compare with folder..."))

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Min difference:")))
        top.addWidget(self.delta_spin)
        top.addWidget(QLabel(self.tr("Isolation:")))
        top.addWidget(self.z_spin)
        top.addWidget(QLabel(self.tr("Show:")))
        top.addWidget(self.view_combo)
        top.addWidget(self.compare_button)
        top.addWidget(self.folder_button)
        top.addStretch()

        self.viewer = ImageViewer(self.image, self.image)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["x", "y", "kind", "channel", "difference", "isolation"])
        self.table.setMaximumHeight(160)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.compare_label = QLabel()
        self.compare_label.setWordWrap(True)
        self.compare_label.setTextFormat(Qt.RichText)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer)
        layout.addWidget(self.summary)
        layout.addWidget(self.table)
        layout.addWidget(self.compare_label)

        self.delta_spin.valueChanged.connect(self.detect)
        self.z_spin.valueChanged.connect(self.detect)
        self.view_combo.currentIndexChanged.connect(self.render)
        self.compare_button.clicked.connect(self.compare_image)
        self.folder_button.clicked.connect(self.compare_folder)
        self.detect()

    def detect(self):
        self.defects = H.find(self.image, self.delta_spin.value(), self.z_spin.value())
        self.table.setRowCount(min(len(self.defects), 200))
        for r, d in enumerate(self.defects[:200]):
            for c, v in enumerate([d.x, d.y, d.kind, CHANNELS[d.channel], f"{d.delta:+.0f}", f"{d.z:.1f}"]):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))
        hot = sum(d.kind == "hot" for d in self.defects)
        self.summary.setText(
            f"<b>{len(self.defects)}</b> isolated pixels ({hot} hot, {len(self.defects) - hot} dead)."
            + (" Listing the 200 most isolated." if len(self.defects) > 200 else "")
            + "<br><i>Single pixels in stars, specular glints or noise also qualify: one image alone proves little. "
            "A defect is a sensor's when another photo from the same camera has it at the same place; use the "
            "compare buttons. JPEG below about quality 90 erases most single pixel defects.</i>"
        )
        self.compare_label.clear()
        self.render()

    def render(self):
        mode = self.view_combo.currentIndex()
        if mode == 0:
            out = H.overlay(self.image, self.defects)
        else:
            fixed = H.repair(self.image, self.defects)
            if mode == 1:
                out = fixed
            else:
                diff = np.abs(self.image.astype(np.int16) - fixed.astype(np.int16)) * 8
                out = np.clip(diff, 0, 255).astype(np.uint8)
        self.viewer.update_processed(out)

    def _match_text(self, name: str, m: H.Match) -> str:
        verdict = (
            "<b style='color:#d00'>shared sensor defects: very likely the same camera</b>"
            if m.p_value < 1e-3
            else "no more shared defects than chance"
        )
        return (
            f"{name}: {len(m.shared)} of {m.n_a} defects shared (chance expects {m.expected:.2f}), "
            f"p = {_fmt_p(m.p_value)}: {verdict}"
        )

    def compare_image(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Image from the suspected camera"), os.path.dirname(self.filename or ""))
        if not path:
            return
        other = cv.imread(path, cv.IMREAD_COLOR)
        if other is None:
            self.compare_label.setText("Could not read that image.")
            return
        if other.shape[:2] != self.image.shape[:2]:
            self.compare_label.setText(
                f"{os.path.basename(path)} is {other.shape[1]}x{other.shape[0]}, this image is "
                f"{self.image.shape[1]}x{self.image.shape[0]}: a crop or resize moves every defect, so they cannot be compared."
            )
            return
        m = H.match(self.defects, H.find(other, self.delta_spin.value(), self.z_spin.value()), self.image.shape[:2], 1)
        self.compare_label.setText(self._match_text(os.path.basename(path), m))
        self.info_message.emit(f"Dead/hot pixels compared with {os.path.basename(path)}")

    def compare_folder(self):
        folder = QFileDialog.getExistingDirectory(self, self.tr("Folder of photos"), os.path.dirname(self.filename or ""))
        if not folder:
            return
        own = os.path.abspath(self.filename) if self.filename else None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            results = H.compare_folder(
                self.defects, self.image.shape[:2], folder, 1, None, self.delta_spin.value(), self.z_spin.value()
            )
        finally:
            QApplication.restoreOverrideCursor()
        results = [(p, m) for p, m in results if os.path.abspath(p) != own]
        if not results:
            self.compare_label.setText("No image of the same size in that folder.")
            return
        lines = [self._match_text(os.path.basename(p), m) for p, m in results[:15]]
        n = len(results)
        hits = sum(m.p_value < 1e-3 / n for _, m in results)
        self.compare_label.setText(
            f"{n} same sized images; {hits} share defects beyond chance after Bonferroni over the folder.<br>"
            + "<br>".join(lines)
        )
        self.info_message.emit(f"Dead/hot pixels compared with {n} images")
