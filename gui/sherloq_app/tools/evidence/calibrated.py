"""Calibrated scores: how unusual is this photo next to clean ones from the same source?

The analyst points at a folder of photos known to be clean that come from the
same camera or app as the questioned one. Every selected tool scores each of
them (cached in the folder), and the questioned photo's score becomes a p
value: the share of clean photos that look at least as suspicious. The math
lives in ``gui.sherloq_app.core.calibration``.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.core import calibration as cal
from gui.sherloq_app.ui.tools import ToolWidget, disable_if_missing, keep_alive

DEFAULT_TOOLS = {"ela", "wavelet_noise", "minmax", "jpeg_ghost", "noiseprint"}


class CalibrationWorker(QThread):
    progress = Signal(int, int, str)
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, path, folder, names):
        super().__init__()
        self.image, self.path, self.folder, self.names = image, path, folder, names

    def run(self):
        try:
            ref = cal.score_references(self.folder, self.names, self.progress.emit)
            if ref.n == 0:
                self.error.emit("The folder holds no readable images.")
                return
            res = cal.calibrate(self.image, ref, self.names)
            combined = cal.combined_p({r.detector: r.score for r in res}, ref, self.names)
            info = cal.describe(self.image, self.path)
            self.result_ready.emit((ref, res, combined, cal.comparability(info, ref)))
        except Exception as e:  # noqa: BLE001
            self.error.emit(str(e))


class CalibratedWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.image = image
        self.folder = QSettings().value("calibration_folder", "", str)
        self.worker = None

        ref_box = QGroupBox("Clean reference photos")
        self.folder_label = QLabel()
        self.folder_label.setWordWrap(True)
        choose = QPushButton("Choose Folder...")
        choose.clicked.connect(self._choose)
        hint = QLabel(
            "Use photos known to be untouched from the same camera or app, at the same size and "
            "compression as the questioned one. 20 or more allow p values down to 0.05; 100 or more "
            "are better. Tip: the PRNU tool's Group Folder By Camera tab finds them in a mixed folder."
        )
        hint.setWordWrap(True)
        rl = QVBoxLayout(ref_box)
        rl.addWidget(self.folder_label)
        rl.addWidget(choose)
        rl.addWidget(hint)

        tools_box = QGroupBox("Tools")
        self.tool_list = QListWidget()
        for name, det in DETECTORS.items():
            item = QListWidgetItem(det.tool)
            item.setData(Qt.UserRole, name)
            item.setToolTip(det.rule)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in DEFAULT_TOOLS else Qt.Unchecked)
            disable_if_missing(item, det)
            self.tool_list.addItem(item)
        self.tool_list.setMaximumHeight(140)
        self.run_button = QPushButton("Calibrate")
        self.run_button.clicked.connect(self._run)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        tl = QVBoxLayout(tools_box)
        tl.addWidget(self.tool_list)
        tl.addWidget(self.run_button)
        tl.addWidget(self.progress)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Tool", "This photo", "Clean median", "p value"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        self.warnings.setTextFormat(Qt.RichText)

        left = QVBoxLayout()
        left.addWidget(ref_box)
        left.addWidget(tools_box)
        left.addStretch()
        right = QVBoxLayout()
        right.addWidget(self.table, 1)
        right.addWidget(self.summary)
        right.addWidget(self.warnings)
        main = QHBoxLayout(self)
        main.addLayout(left, 2)
        main.addLayout(right, 3)
        self._update_folder()

    def _update_folder(self):
        if self.folder and os.path.isdir(self.folder):
            n = len(cal.list_images(self.folder))
            self.folder_label.setText(f"<b>{self.folder}</b><br>{n} images")
            self.run_button.setEnabled(n > 0)
        else:
            self.folder_label.setText("No folder chosen.")
            self.run_button.setEnabled(False)

    def _choose(self):
        folder = QFileDialog.getExistingDirectory(self, "Clean Reference Photos", self.folder or "")
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder):
        self.folder = folder
        QSettings().setValue("calibration_folder", folder)
        self._update_folder()

    def selected_tools(self) -> list[str]:
        out = []
        for i in range(self.tool_list.count()):
            item = self.tool_list.item(i)
            if item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    def _run(self):
        names = self.selected_tools()
        if not names or not self.folder:
            return
        self.run_button.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.summary.setText("Scoring reference photos (cached for next time)...")
        self.warnings.clear()
        self.worker = CalibrationWorker(self.image, self.filename, self.folder, names)
        keep_alive(self.worker)
        self.worker.progress.connect(self._on_progress)
        self.worker.result_ready.connect(self.show_results)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, i, n, name):
        self.progress.setRange(0, max(n, 1))
        self.progress.setValue(i)
        self.progress.setFormat(f"{i}/{n} {name}")

    def _on_error(self, msg):
        self.run_button.setEnabled(True)
        self.progress.setVisible(False)
        self.summary.setText(f"Error: {msg}")

    def show_results(self, out):
        ref, results, combined, warnings = out
        self.run_button.setEnabled(True)
        self.progress.setVisible(False)
        self.table.setRowCount(len(results))
        for row, r in enumerate(results):
            cells = [DETECTORS[r.detector].tool, f"{r.score:.3g}", f"{r.reference_median:.3g}", f"{r.p_value:.3g}"]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col == 3 and r.p_value <= 0.05:
                    item.setForeground(QBrush(QColor(220, 0, 0)))
                self.table.setItem(row, col, item)
        floor = cal.smallest_possible_p(ref.n)
        if combined <= 0.05:
            verdict = "<b style='color:#d00'>unusual</b> for this source"
        elif combined <= 0.2:
            verdict = "<b>somewhat unusual</b>"
        else:
            verdict = "<b>within the normal range</b> of the clean photos"
        self.summary.setText(
            f"<b>Combined p = {combined:.3g}</b> against {ref.n} clean photos: {verdict}. "
            f"Read p as: a clean photo from this source scores like this {combined * 100:.1f}% of the time "
            f"or more often (smallest possible value {floor:.2g})."
        )
        notes = list(warnings)
        if ref.errors:
            notes.append(f"{len(ref.errors)} reference file(s) had errors and were skipped or scored as failed.")
        self.warnings.setText(
            "".join(f"<p style='color:#b60'>Warning: {w}</p>" for w in notes)
            + "<p>The guarantee holds only if the clean photos are exchangeable with the questioned one: "
            "same source, same processing, chosen without looking at the scores.</p>"
        )
        self.info_message.emit(f"Calibrated: combined p = {combined:.3g} vs {ref.n} references")
