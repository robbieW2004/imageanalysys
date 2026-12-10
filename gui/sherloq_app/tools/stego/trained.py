"""Trained Steganalysis: classifiers trained on LSB matching and HILL
adaptive embedding score tiles of the image; the mean tile vote is compared
with a threshold set at 5% false alarms on clean camera photos."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from gui.sherloq_app.core import stego_ml
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


def vote_overlay(image: np.ndarray, grid, votes: np.ndarray) -> np.ndarray:
    """Tiles coloured by their vote (blue 0 to red 1) over a dimmed image."""
    base = np.asarray(image)[:, :, :3]
    out = (base.astype(np.float32) * 0.45).astype(np.uint8)
    colors = cv.applyColorMap(np.clip(np.asarray(votes) * 255, 0, 255).astype(np.uint8).reshape(-1, 1), cv.COLORMAP_JET)
    for (y, x, s), c in zip(grid, colors[:, 0]):
        patch = out[y : y + s, x : x + s].astype(np.float32)
        out[y : y + s, x : x + s] = (patch * 0.5 + c.astype(np.float32) * 0.5).astype(np.uint8)
        cv.rectangle(out, (x, y), (x + s - 1, y + s - 1), (255, 255, 255), max(1, s // 128))
    return out


def run(image):
    return stego_ml.analyse(image)


class TrainedStegoWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.verdicts, self.grid = [], []
        self.summary = QLabel(self.tr("Scoring tiles..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.view_combo = QComboBox()
        self.view_combo.setToolTip(self.tr("Show each tile's vote (share of the base classifiers calling it stego) for this model"))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            [self.tr("Embedding"), self.tr("Mean vote"), self.tr("Threshold"), self.tr("Tiles above"), self.tr("Verdict")]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(110)
        self.viewer = ImageViewer(image, image)

        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("Tile votes:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.table)
        layout.addWidget(self.viewer, 1)
        layout.addWidget(self.summary)

        self.view_combo.currentIndexChanged.connect(self.show_view)
        self.worker = Worker(run, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, result):
        self.verdicts, self.grid = result
        if not self.verdicts:
            if not stego_ml.load_models():
                text = self.tr("No trained models found in gui/models (train them with python -m gui.sherloq_app.bench.train_stego).")
            else:
                text = self.tr("The models are trained on colour photos: this image is grey or smaller than 64 pixels.")
            self.summary.setText(text)
            return
        self.table.setRowCount(len(self.verdicts))
        lines = []
        for i, v in enumerate(self.verdicts):
            above = int((v.votes > v.tile_threshold).sum())
            verdict = self.tr("Hidden data likely") if v.flagged else self.tr("Not detected")
            for col, text in enumerate((v.name, f"{v.score:.3f}", f"{v.threshold:.3f}", f"{above} of {len(v.votes)}", verdict)):
                self.table.setItem(i, col, QTableWidgetItem(text))
            det = v.meta.get("detection", {})
            rates = ", ".join(f"{float(r):g}: {d.get('all', 0):.0%}" for r, d in det.items())
            lines.append(f"<b>{v.name}</b>: {verdict.lower()}" + (f" (detected on held out photos at bits per value {rates})" if rates else ""))
            self.view_combo.addItem(v.name)
        tiles = len(self.grid)
        size = self.grid[0][2] if self.grid else 0
        self.summary.setText(
            "<br>".join(lines)
            + f"<br><i>{tiles} tiles of {size} px. Thresholds give about 5% false alarms on clean camera photos. "
            "Trained on decoded camera JPEGs, full size and reduced: other sources (scans, screenshots, generated or heavily "
            "processed images) can score high without hidden data, and short messages are not detectable.</i>"
        )
        self.show_view()

    def show_view(self):
        k = self.view_combo.currentIndex()
        if 0 <= k < len(self.verdicts):
            self.viewer.update_processed(vote_overlay(self.image, self.grid, self.verdicts[k].votes))
