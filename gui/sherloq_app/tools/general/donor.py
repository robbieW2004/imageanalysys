"""Donor search: find the photo in a folder that a region (or the whole
image) was taken from, with where it sits there and how it was scaled and
turned. The math lives in ``gui.sherloq_app.core.provenance``."""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QPointF, QThread, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPolygonF
from PySide6.QtWidgets import (
    QFileDialog,
    QGraphicsPolygonItem,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import provenance as PV
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import DynamicView

REGION = QColor(0, 200, 255)
FOUND = QColor(255, 60, 60)


class SearchWorker(QThread):
    progress = Signal(int, int, str)
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, roi, folder, index, exclude, min_inliers):
        super().__init__()
        self.image, self.roi, self.folder = image, roi, folder
        self.index, self.exclude, self.min_inliers = index, exclude, min_inliers

    def run(self):
        try:
            stop = self.isInterruptionRequested
            if self.index is None:
                paths = PV.list_images(self.folder)
                self.index = PV.index(paths, lambda k, n: self.progress.emit(k, n, "Describing"), stop)
            if stop():
                return
            query = PV.extract(self.image, self.roi)
            found = PV.search(query, self.index, self.min_inliers, self.exclude, lambda k, n: self.progress.emit(k, n, "Matching"), stop)
            self.result_ready.emit((self.index, query, found))
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"{type(e).__name__}: {e}")


class DonorWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename, self.image = filename, image
        self.folder = os.path.dirname(filename) if filename else ""
        self.index = None
        self.index_folder = None
        self.roi = None
        self.pending = None
        self.found = []
        self.worker = None
        self.overlay, self.donor_overlay = [], []

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)
        self.donor_view = DynamicView(np.zeros((8, 8, 3), np.uint8))

        self.folder_button = QPushButton(self.tr("Folder..."))
        self.folder_button.setToolTip(self.tr("Folder of candidate donor photos (searched with its subfolders)"))
        self.folder_button.clicked.connect(self._choose_folder)
        self.folder_label = QLabel()
        self.region_button = QPushButton(self.tr("Select Region"))
        self.region_button.setCheckable(True)
        self.region_button.setToolTip(self.tr("Click two opposite corners of the suspect region"))
        whole = QPushButton(self.tr("Whole Image"))
        whole.clicked.connect(self._whole)
        self.min_inliers = QSpinBox()
        self.min_inliers.setRange(4, 1000)
        self.min_inliers.setValue(PV.MIN_INLIERS)
        self.min_inliers.setToolTip(self.tr("Matching points needed to report a donor; unrelated photos reach about 4"))
        self.search_button = QPushButton(self.tr("Search"))
        self.search_button.clicked.connect(self._search)
        self.stop_button = QPushButton(self.tr("Stop"))
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        top = QHBoxLayout()
        top.addWidget(self.folder_button)
        top.addWidget(self.folder_label, 1)
        top.addWidget(self.region_button)
        top.addWidget(whole)
        top.addWidget(QLabel(self.tr("Min matches:")))
        top.addWidget(self.min_inliers)
        top.addWidget(self.search_button)
        top.addWidget(self.stop_button)

        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        right = QVBoxLayout()
        right.addWidget(self.donor_view, 3)
        right.addWidget(self.list, 1)
        side = QWidget()
        side.setLayout(right)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        split.addWidget(side)
        split.setSizes([1000, 1000])

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.progress)
        layout.addWidget(split, 1)
        layout.addWidget(self.summary)
        self._update_labels()

    # interaction ---------------------------------------------------------------

    def _choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, self.tr("Candidate donor photos"), self.folder)
        if folder:
            self.folder = folder
            self._update_labels()

    def _on_click(self, x, y):
        if not self.region_button.isChecked():
            return
        if self.pending is None:
            self.pending = (x, y)
            return
        (x0, y0), self.pending = self.pending, None
        h, w = self.image.shape[:2]
        x0, x1 = sorted((min(max(x0, 0), w), min(max(x, 0), w)))
        y0, y1 = sorted((min(max(y0, 0), h), min(max(y, 0), h)))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            self.roi = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        self.region_button.setChecked(False)
        self._update_labels()

    def _whole(self):
        self.roi = None
        self.pending = None
        self._update_labels()

    def _update_labels(self):
        self.folder_label.setText(self.folder or self.tr("no folder"))
        region = f"region {self.roi[2]} x {self.roi[3]} at ({self.roi[0]}, {self.roi[1]})" if self.roi else "the whole image"
        if not self.found:
            self.summary.setText(
                self.tr(
                    f"Searching for {region}. Pick a folder of candidate photos, select the suspect region and press "
                    "Search. Matching survives scaling, rotation, cropping, recompression and colour changes, but not "
                    "mirroring or heavy retouching; flat regions (sky, walls) have too few features."
                )
            )
        self._draw_region()

    def _draw_region(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        if self.roi is not None:
            x, y, w, h = self.roi
            self._poly(self.view, self.overlay, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], REGION)

    def _poly(self, view, store, pts, color):
        item = QGraphicsPolygonItem(QPolygonF([QPointF(float(a), float(b)) for a, b in pts]))
        item.setPen(_pen(color, 2.5))
        item.setBrush(QBrush(Qt.NoBrush))
        item.setZValue(3)
        view.scene.addItem(item)
        store.append(item)

    # search --------------------------------------------------------------------

    def _search(self):
        if not self.folder or not os.path.isdir(self.folder):
            self.summary.setText(self.tr("Choose a folder of candidate photos first."))
            return
        index = self.index if self.index_folder == self.folder else None
        self.worker = SearchWorker(self.image, self.roi, self.folder, index, self.filename, self.min_inliers.value())
        self.worker.progress.connect(self._progress)
        self.worker.result_ready.connect(self._finished)
        self.worker.error.connect(lambda m: self._done(f"<b>Error:</b> {m}"))
        self.worker.finished.connect(lambda: self._running(False))
        keep_alive(self.worker)
        self._running(True)
        self.worker.start()

    def _stop(self):
        if self.worker is not None:
            self.worker.requestInterruption()

    def _running(self, on):
        self.search_button.setEnabled(not on)
        self.stop_button.setEnabled(on)
        self.progress.setVisible(on)

    def _progress(self, k, n, stage):
        self.progress.setMaximum(max(n, 1))
        self.progress.setValue(k)
        self.progress.setFormat(f"{stage} %v / %m")

    def _done(self, text):
        self.summary.setText(text)

    def _finished(self, result):
        index, query, found = result
        self.index, self.index_folder = index, self.folder
        self.found = found
        self.list.clear()
        for m in found:
            self.list.addItem(
                f"{os.path.relpath(m.path, self.folder)}   {m.inliers} matching points   "
                f"pasted at scale {1 / m.scale:.2f}, turned {m.angle:+.1f}°"
            )
        what = "region" if self.roi else "image"
        if not len(query.points):
            text = f"The {what} has no distinctive features to search with."
        elif found:
            best = found[0]
            text = (
                f"<b>{len(found)} candidate(s) contain the {what}</b> (of {len(index)} photos). Best: "
                f"{os.path.basename(best.path)} with {best.inliers} matching points (outlined in red); it was pasted here "
                f"{'enlarged' if best.scale < 1 else 'shrunk'} by {max(best.scale, 1 / best.scale):.2f} and turned "
                f"{best.angle:+.1f}° (counter-clockwise)."
            )
        else:
            text = f"No photo of {len(index)} contains the {what} ({len(query.points)} features searched)."
        self.summary.setText(text)
        if found:
            self.list.setCurrentRow(0)
        else:
            self.donor_view.set_image(np.zeros((8, 8, 3), np.uint8))

    def _show(self, row):
        for item in self.donor_overlay:
            self.donor_view.scene.removeItem(item)
        self.donor_overlay = []
        if not 0 <= row < len(self.found):
            return
        m = self.found[row]
        img = PV.read(m.path)
        if img is None:
            return
        self.donor_view.set_image(img)
        h, w = self.image.shape[:2]
        roi = self.roi or (0, 0, w, h)
        self._poly(self.donor_view, self.donor_overlay, m.donor_outline(roi), FOUND)
        self.donor_view.zoom_fit()
