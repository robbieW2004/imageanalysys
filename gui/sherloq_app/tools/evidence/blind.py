"""Blind spot map: where in this image could each tool have caught an edit?

Plants small synthetic edits across the image (a few cells at a time), reruns
the selected tools, and marks every cell green where the edit stood out from
its surroundings and red where it did not. The method is described in
``gui.sherloq_app.core.detectability``.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.core import detectability as dt
from gui.sherloq_app.ui.tools import ToolWidget, disable_if_missing, keep_alive
from gui.sherloq_app.ui.viewer import DynamicView

EDIT_LABELS = {
    "noise": "Added noise (sigma 3 to 8)",
    "recompress": "Patch with another JPEG history (q 50 to 80)",
    "resample": "Rescaled patch (0.7 to 1.5x)",
    "median": "Median filtered patch (3 or 5 px)",
    "contrast": "Gamma changed patch (0.6 to 1.6)",
    "relight": "Recoloured patch (warmer or cooler light)",
}
FAST = {"ela", "wavelet_noise", "minmax", "jpeg_ghost", "noiseprint"}
GREEN = np.array([60, 200, 60], np.float32)  # BGR
RED = np.array([60, 60, 230], np.float32)


def render_overlay(image: np.ndarray, detected: np.ndarray, cell: int, alpha: float = 0.45) -> np.ndarray:
    """Tint each tested cell green (detected) or red (blind) and draw the grid."""
    base = image if image.ndim == 3 else cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    out = base.astype(np.float32)
    rows, cols = detected.shape
    tint = np.where(detected[..., None], GREEN, RED)
    big = np.kron(tint, np.ones((cell, cell, 1), np.float32))
    h, w = rows * cell, cols * cell
    out[:h, :w] = (1 - alpha) * out[:h, :w] + alpha * big
    out = out.astype(np.uint8)
    for r in range(rows + 1):
        cv.line(out, (0, r * cell), (w, r * cell), (40, 40, 40), 1)
    for c in range(cols + 1):
        cv.line(out, (c * cell, 0), (c * cell, h), (40, 40, 40), 1)
    return out


class BlindWorker(QThread):
    progress = Signal(str, int, int)
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, names, edit, cell):
        super().__init__()
        self.image, self.names, self.edit, self.cell = image, names, edit, cell

    def run(self):
        try:
            res = dt.blind_spots(self.image, self.names, self.edit, self.cell, progress=self.progress.emit)
            self.result_ready.emit(res)
        except Exception as e:  # noqa: BLE001
            self.error.emit(str(e))


class BlindSpotWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.results: list[dt.BlindSpotResult] = []
        self.worker = None

        self.view = DynamicView(image)

        setup = QGroupBox("Test")
        self.edit_combo = QComboBox()
        for key, label in EDIT_LABELS.items():
            self.edit_combo.addItem(label, key)
        self.edit_combo.setToolTip("The kind of edit to plant. Pick the one you want to rule out.")
        self.cell_spin = QSpinBox()
        self.cell_spin.setRange(24, 256)
        self.cell_spin.setSingleStep(8)
        self.cell_spin.setValue(64)
        self.cell_spin.setSuffix(" px")
        self.cell_spin.setToolTip("Size of each planted edit; smaller edits are harder to find.")
        self.tool_list = QListWidget()
        for name, det in DETECTORS.items():
            if name == "copy_move":  # planted edits are not copies
                continue
            item = QListWidgetItem(det.tool)
            item.setData(Qt.UserRole, name)
            item.setToolTip(det.rule)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in FAST else Qt.Unchecked)
            disable_if_missing(item, det)
            self.tool_list.addItem(item)
        self.tool_list.setMaximumHeight(130)
        self.run_button = QPushButton("Map Blind Spots")
        self.run_button.clicked.connect(self._run)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        form = QVBoxLayout(setup)
        row = QHBoxLayout()
        row.addWidget(QLabel("Edit:"))
        row.addWidget(self.edit_combo, 1)
        form.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Edit size:"))
        row.addWidget(self.cell_spin)
        row.addStretch()
        form.addLayout(row)
        form.addWidget(self.tool_list)
        form.addWidget(self.run_button)
        form.addWidget(self.progress)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Tool", "Area where found"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.cellClicked.connect(lambda row, _: self.show_combo.setCurrentIndex(row + 1))
        self.show_combo = QComboBox()
        self.show_combo.currentIndexChanged.connect(self._show)
        self.summary = QLabel(
            "Green: an edit of this kind and size here would stand out in the tool's map. "
            "Red: it would not, so a clean map there proves nothing."
        )
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)

        panel = QVBoxLayout()
        panel.addWidget(setup)
        panel.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show:"))
        row.addWidget(self.show_combo, 1)
        panel.addLayout(row)
        panel.addWidget(self.summary)
        side = QWidget()
        side.setLayout(panel)
        side.setMaximumWidth(420)

        main = QHBoxLayout(self)
        main.addWidget(self.view, 1)
        main.addWidget(side)

    def selected_tools(self) -> list[str]:
        out = []
        for i in range(self.tool_list.count()):
            item = self.tool_list.item(i)
            if item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    def _run(self):
        names = self.selected_tools()
        if not names:
            return
        cell = self.cell_spin.value()
        if min(self.image.shape[:2]) // cell < 3:
            self.summary.setText("The image is too small for this edit size: lower it.")
            return
        self.run_button.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(names) * 10)
        self.progress.setValue(0)
        self._done = 0
        self.worker = BlindWorker(self.image, names, self.edit_combo.currentData(), cell)
        keep_alive(self.worker)
        self.worker.progress.connect(self._on_progress)
        self.worker.result_ready.connect(self.show_results)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, name, i, n):
        if i == n:
            self._done += 1
        self.progress.setMaximum(len(self.selected_tools()) * n)
        self.progress.setValue(self._done * n + (0 if i == n else i))
        self.progress.setFormat(f"{DETECTORS[name].tool}: %p%")

    def _on_error(self, msg):
        self.run_button.setEnabled(True)
        self.progress.setVisible(False)
        self.summary.setText(f"Error: {msg}")

    def show_results(self, results):
        self.results = results
        self.run_button.setEnabled(True)
        self.progress.setVisible(False)
        self.table.setRowCount(len(results))
        for row, r in enumerate(results):
            self.table.setItem(row, 0, QTableWidgetItem(DETECTORS[r.detector].tool))
            self.table.setItem(row, 1, QTableWidgetItem(f"{100 * r.coverage():.0f}%"))
        any_tool = dt.combined(results)
        self.show_combo.blockSignals(True)
        self.show_combo.clear()
        self.show_combo.addItem("All tools combined")
        for r in results:
            self.show_combo.addItem(DETECTORS[r.detector].tool)
        self.show_combo.blockSignals(False)
        self.show_combo.setCurrentIndex(0)
        self._show(0)
        edit = EDIT_LABELS[results[0].edit].split(" (")[0]
        edit = edit[0].lower() + edit[1:]
        self.summary.setText(
            f"<b>{100 * any_tool.mean():.0f}%</b> of the image would reveal a {results[0].cell} px edit "
            f"({edit}) to at least one tool. Green: an edit here would stand out in the tool's map. "
            "Red: it would not, so a clean map there proves nothing."
        )
        self.info_message.emit(f"Blind spots: {100 * any_tool.mean():.0f}% of the image covered")

    def _show(self, idx):
        if not self.results or idx < 0:
            return
        r0 = self.results[0]
        detected = dt.combined(self.results) if idx == 0 else self.results[idx - 1].detected()
        self.view.set_image(render_overlay(self.image, detected, r0.cell))
