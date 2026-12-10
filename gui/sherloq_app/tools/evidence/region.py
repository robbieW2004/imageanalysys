"""Region hypothesis test: is the area I suspect really different?

The analyst outlines a region (polygon or rectangle, or loads a mask). Every
selected tool runs once on the whole image; the region's mean score is ranked
against the same shape placed everywhere else. The math lives in
``gui.sherloq_app.core.region_test``.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGraphicsEllipseItem,
    QGraphicsPolygonItem,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.core import region_test as rt
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget, disable_if_missing, keep_alive

REGION_COLOR = QColor(255, 60, 60)
REGION_FILL = QColor(255, 60, 60, 50)


def render_map(score: np.ndarray) -> np.ndarray:
    """Score map to a colour image, stretched between the 1st and 99th percentile."""
    lo, hi = np.percentile(score, [1, 99])
    norm = np.clip((score - lo) / (hi - lo + 1e-12), 0, 1)
    return cv.applyColorMap((norm * 255).astype(np.uint8), cv.COLORMAP_INFERNO)


def verdict(p: float | None) -> str:
    if p is None:
        return "region too large"
    if p <= 0.01:
        return "strongly different"
    if p <= 0.05:
        return "different"
    if p <= 0.2:
        return "weak"
    return "not different"


class RegionWorker(QThread):
    progress = Signal(str)
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, mask, names):
        super().__init__()
        self.image, self.mask, self.names = image, mask, names

    def run(self):
        try:
            self.result_ready.emit(rt.region_test(self.image, self.mask, self.names, self.progress.emit))
        except Exception as e:  # noqa: BLE001
            self.error.emit(str(e))


class RegionTestWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.shape = image.shape[:2]
        self.points: list[tuple[float, float]] = []
        self.mask: np.ndarray | None = None
        self.maps: dict[str, np.ndarray] = {}
        self.overlay = []
        self.worker = None

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)

        region_box = QGroupBox("Suspected region")
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(["Polygon", "Rectangle"])
        self.shape_combo.setToolTip("Polygon: click each corner, then Close. Rectangle: click two opposite corners.")
        self.shape_combo.currentIndexChanged.connect(self._clear_region)
        self.shape_combo.currentIndexChanged.connect(
            lambda: self.close_button.setEnabled(self.shape_combo.currentText() == "Polygon")
        )
        self.close_button = QPushButton("Close Polygon")
        self.close_button.clicked.connect(self._close_polygon)
        clear = QPushButton("Clear")
        clear.clicked.connect(self._clear_region)
        load = QPushButton("Load Mask...")
        load.setToolTip("Any image of the same size; nonzero pixels form the region.")
        load.clicked.connect(self._load_mask)
        self.region_label = QLabel()
        row = QHBoxLayout()
        row.addWidget(self.shape_combo)
        row.addWidget(self.close_button)
        row2 = QHBoxLayout()
        row2.addWidget(clear)
        row2.addWidget(load)
        rl = QVBoxLayout(region_box)
        rl.addLayout(row)
        rl.addLayout(row2)
        rl.addWidget(self.region_label)

        tools_box = QGroupBox("Tools to test")
        self.tool_list = QListWidget()
        for name, det in DETECTORS.items():
            item = QListWidgetItem(det.tool)
            item.setData(Qt.UserRole, name)
            item.setToolTip(det.rule)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            disable_if_missing(item, det)
            self.tool_list.addItem(item)
        self.tool_list.setMaximumHeight(140)
        self.run_button = QPushButton("Run Test")
        self.run_button.clicked.connect(self._run)
        tl = QVBoxLayout(tools_box)
        tl.addWidget(self.tool_list)
        tl.addWidget(self.run_button)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Tool", "Ratio", "p value", "Verdict"])
        self.table.horizontalHeaderItem(1).setToolTip("Mean score in the region divided by the median elsewhere")
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.cellClicked.connect(self._row_clicked)
        self.summary = QLabel("Outline a region, then Run Test.")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.map_combo = QComboBox()
        self.map_combo.addItem("Image")
        self.map_combo.currentIndexChanged.connect(self._show_map)

        help_label = QLabel(
            "p value: share of same shaped regions elsewhere in this image that score at least as high. "
            "Neighbouring placements overlap in content, so read it as a rank, not an exact error rate. "
            "Combined: smallest p times the number of tools (Bonferroni)."
        )
        help_label.setWordWrap(True)

        panel = QVBoxLayout()
        panel.addWidget(region_box)
        panel.addWidget(tools_box)
        panel.addWidget(self.table, 1)
        panel.addWidget(self.summary)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Show:"))
        row3.addWidget(self.map_combo, 1)
        panel.addLayout(row3)
        panel.addWidget(help_label)
        side = QWidget()
        side.setLayout(panel)
        side.setMaximumWidth(470)

        main = QHBoxLayout(self)
        main.addWidget(self.view, 1)
        main.addWidget(side)
        self._update_region_label()

    # region editing ------------------------------------------------------------

    def _on_click(self, x, y):
        x = float(np.clip(x, 0, self.shape[1] - 1))
        y = float(np.clip(y, 0, self.shape[0] - 1))
        if self.mask is not None:  # start a new region
            self.mask = None
            self.points = []
        self.points.append((x, y))
        if self.shape_combo.currentText() == "Rectangle" and len(self.points) == 2:
            (x0, y0), (x1, y1) = self.points
            self.points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            self._finish()
        self._redraw()

    def _close_polygon(self):
        if len(self.points) >= 3:
            self._finish()
            self._redraw()

    def _finish(self):
        mask = rt.polygon_mask(self.shape, self.points)
        self.set_mask(mask if mask.any() else None)

    def set_mask(self, mask):
        self.mask = mask
        self._update_region_label()

    def _clear_region(self):
        self.points = []
        self.mask = None
        self._update_region_label()
        self._redraw()

    def _load_mask(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Mask", "", "Images (*.png *.jpg *.bmp *.tif *.tiff)")
        if not path:
            return
        m = cv.imread(path, cv.IMREAD_GRAYSCALE)
        if m is None or m.shape != self.shape:
            QMessageBox.warning(self, "Load Mask", "The mask must be an image with the same size as the photo.")
            return
        self.points = []
        self.set_mask(m > 0)
        self._redraw()

    def _update_region_label(self):
        if self.mask is None:
            self.region_label.setText("No region yet.")
        else:
            frac = 100 * self.mask.sum() / self.mask.size
            self.region_label.setText(f"Region: {int(self.mask.sum())} pixels ({frac:.1f}% of the image).")
        self.run_button.setEnabled(self.mask is not None)

    # drawing ---------------------------------------------------------------------

    def _add(self, item, z):
        item.setZValue(z)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _redraw(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        if self.mask is not None and not self.points:  # loaded mask: draw its outline
            contours, _ = cv.findContours(self.mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            polys = [c[:, 0, :] for c in contours]
        else:
            polys = [np.asarray(self.points)] if self.points else []
        for poly in polys:
            qpoly = QPolygonF([QPointF(float(x), float(y)) for x, y in poly])
            item = QGraphicsPolygonItem(qpoly)
            item.setPen(_pen(REGION_COLOR, 2.0, dashed=self.mask is None))
            if self.mask is not None:
                item.setBrush(QBrush(REGION_FILL))
            self._add(item, 2)
        if self.mask is None:
            for x, y in self.points:
                dot = QGraphicsEllipseItem(-4, -4, 8, 8)
                dot.setPos(x, y)
                dot.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
                dot.setBrush(QBrush(REGION_COLOR))
                dot.setPen(QPen(REGION_COLOR))
                self._add(dot, 3)

    # analysis --------------------------------------------------------------------

    def selected_tools(self) -> list[str]:
        out = []
        for i in range(self.tool_list.count()):
            item = self.tool_list.item(i)
            if item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    def _run(self):
        names = self.selected_tools()
        if self.mask is None or not names:
            return
        self.run_button.setEnabled(False)
        self.summary.setText("Running...")
        self.worker = RegionWorker(self.image, self.mask, names)
        keep_alive(self.worker)
        self.worker.progress.connect(lambda n: self.summary.setText(f"Running {DETECTORS[n].tool}..."))
        self.worker.result_ready.connect(self.show_results)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_error(self, msg):
        self.run_button.setEnabled(True)
        self.summary.setText(f"Error: {msg}")

    def show_results(self, out):
        results, maps = out
        self.results, self.maps = results, maps
        self.run_button.setEnabled(self.mask is not None)
        self.table.setRowCount(len(results))
        for row, r in enumerate(results):
            name = DETECTORS[r.detector].tool if r.detector in DETECTORS else r.detector
            ratio = "" if r.p_value is None else ("n/a" if np.isnan(r.ratio) else f"{r.ratio:.2f}x")
            p = "" if r.p_value is None else f"{r.p_value:.3g}"
            for col, text in enumerate([name, ratio, p, verdict(r.p_value)]):
                cell = QTableWidgetItem(text)
                if col and r.p_value is not None and r.p_value <= 0.05:
                    cell.setForeground(QBrush(QColor(220, 0, 0)))
                cell.setData(Qt.UserRole, r.detector)
                self.table.setItem(row, col, cell)
        combined = rt.bonferroni(r.p_value for r in results)
        if combined is None:
            self.summary.setText("No tool could compare the region: it covers too much of the image.")
        else:
            n = sum(r.p_value is not None for r in results)
            n_ind = max(r.n_independent for r in results)
            text = f"<b>Combined p = {combined:.3g}</b> over {n} tools: <b>{verdict(combined)}</b>."
            if combined <= 0.05:
                text += " At least one tool singles this region out."
            if min(r.p_value for r in results if r.p_value is not None) < 1 / (n_ind + 1):
                text += (
                    f" Only about {n_ind} disjoint copies of the region fit in the image, so a p value "
                    f"below {1 / (n_ind + 1):.2g} means \"most extreme place in the image\" rather than a probability that small."
                )
            self.summary.setText(text)
            self.info_message.emit(f"Region test: combined p = {combined:.3g}")
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        self.map_combo.addItem("Image")
        for name in maps:
            self.map_combo.addItem(f"Map: {DETECTORS[name].tool}", name)
        self.map_combo.blockSignals(False)

    def _row_clicked(self, row, _col):
        name = self.table.item(row, 0).data(Qt.UserRole)
        idx = self.map_combo.findData(name)
        if idx >= 0:
            self.map_combo.setCurrentIndex(idx)

    def _show_map(self, idx):
        name = self.map_combo.itemData(idx)
        self.view.set_image(self.image if name is None else render_map(self.maps[name]))
