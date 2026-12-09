"""Interactive lens distortion check from edges that are straight in the scene.

The user presses Add Edge, clicks points along an edge that is straight in
the world and presses Finish (or Enter). Each edge gets its own distortion
coefficient; edges that need a different one than the rest are flagged.
The math lives in ``gui.sherloq_app.core.distortion``.
"""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainterPath
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsSimpleTextItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import distortion as LD
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget

GOOD = QColor(0, 220, 120)
BAD = QColor(255, 40, 40)
WEAK = QColor(170, 170, 170)
DRAFT = QColor(0, 200, 255)
COMMON = QColor(255, 200, 0)


def _curve(points: np.ndarray, k: float, centre, scale, n: int = 40) -> np.ndarray:
    """The straight line through the points after undistortion with k, drawn back distorted."""
    u = LD.undistort(points, k, centre, scale)
    m = u.mean(0)
    _, _, vt = np.linalg.svd(u - m)
    d = vt[0]
    t = (u - m) @ d
    line = m + np.linspace(t.min(), t.max(), n)[:, None] * d
    return LD.distort(line, k, centre, scale)


class LensWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.height, self.width = image.shape[:2]
        self.edges: list[LD.Edge] = []
        self.result: LD.DistortionCheck | None = None
        self.draft: list[tuple[float, float]] = []
        self.overlay = []

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)

        box = QGroupBox(self.tr("Straight edges"))
        self.add_button = QPushButton(self.tr("Add Edge"))
        self.add_button.setCheckable(True)
        self.add_button.setToolTip(self.tr("Click 3 or more points along an edge that is straight in the world, then Finish (or Enter)"))
        self.add_button.toggled.connect(self._mode)
        self.finish_button = QPushButton(self.tr("Finish Edge"))
        self.finish_button.clicked.connect(self._finish)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(1.5, 6.0)
        self.tolerance.setSingleStep(0.5)
        self.tolerance.setValue(LD.TOLERANCE)
        self.tolerance.setSuffix(self.tr(" sd"))
        self.tolerance.valueChanged.connect(self.update_results)
        self.click_sd = QDoubleSpinBox()
        self.click_sd.setRange(0.3, 5.0)
        self.click_sd.setSingleStep(0.1)
        self.click_sd.setValue(LD.CLICK_SD)
        self.click_sd.setSuffix(" px")
        self.click_sd.setToolTip(self.tr("How precisely the points were clicked (zoom in for 1 px or better)"))
        self.click_sd.valueChanged.connect(self.update_results)
        self.centre_check = QCheckBox(self.tr("Search optical centre (cropped photo, 3+ edges)"))
        self.centre_check.toggled.connect(self.update_results)
        row = QHBoxLayout()
        row.addWidget(self.add_button)
        row.addWidget(self.finish_button)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel(self.tr("Tolerance:")))
        row2.addWidget(self.tolerance)
        row2.addWidget(QLabel(self.tr("Clicks:")))
        row2.addWidget(self.click_sd)
        self.list = QListWidget()
        self.list.setMaximumHeight(220)
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        self.result_label.setTextFormat(Qt.RichText)
        lay = QVBoxLayout(box)
        lay.addLayout(row)
        lay.addLayout(row2)
        lay.addWidget(self.centre_check)
        lay.addWidget(self.list)
        lay.addWidget(self.result_label)
        delete = QPushButton(self.tr("Delete Selected"))
        delete.clicked.connect(self._delete)
        clear = QPushButton(self.tr("Clear All"))
        clear.clicked.connect(self._clear)
        save = QPushButton(self.tr("Save..."))
        save.clicked.connect(self._save)
        load = QPushButton(self.tr("Load..."))
        load.clicked.connect(self._load)
        buttons = QHBoxLayout()
        for b in (delete, clear, save, load):
            buttons.addWidget(b)
        help_label = QLabel(
            self.tr(
                "Mark long edges that are straight in the world (building corners, door and window frames, poles, "
                "shelf edges, the horizon), as far from the image centre as possible: there the lens bends them most. "
                "Spread the points over the whole edge, ends included. Solid curves straighten each edge with its own "
                "coefficient, dashed yellow ones show the common coefficient. An edge pasted from another photo or "
                "another place in the frame needs its own coefficient. Lens corrected photos have none to check."
            )
        )
        help_label.setWordWrap(True)
        panel = QVBoxLayout()
        panel.addWidget(box, 1)
        panel.addLayout(buttons)
        panel.addWidget(help_label)
        side = QWidget()
        side.setLayout(panel)
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(440)
        main = QHBoxLayout(self)
        main.addWidget(self.view, 1)
        main.addWidget(scroll)
        self.update_results()

    # interaction ---------------------------------------------------------------

    def _mode(self, on):
        if not on:
            self.draft = []
        self.redraw()

    def _on_click(self, x, y):
        if not self.add_button.isChecked():
            return
        self.draft.append((float(x), float(y)))
        self.redraw()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._finish()
        elif event.key() == Qt.Key_Escape:
            self.draft = []
            self.redraw()
        super().keyPressEvent(event)

    def _finish(self):
        if len(self.draft) >= LD.MIN_POINTS:
            self.edges.append(LD.Edge(list(self.draft), f"#{len(self.edges) + 1}"))
        self.draft = []
        self.update_results()

    def _rename(self):
        for k, e in enumerate(self.edges):
            e.name = f"#{k + 1}"

    def _delete(self):
        i = self.list.currentRow()
        if 0 <= i < len(self.edges):
            del self.edges[i]
            self._rename()
            self.update_results()

    def _clear(self):
        self.edges.clear()
        self.draft = []
        self.update_results()

    def to_dict(self) -> dict:
        return {"edges": [[list(p) for p in e.points] for e in self.edges]}

    def from_dict(self, data: dict):
        self.edges = [LD.Edge([tuple(p) for p in pts]) for pts in data.get("edges", [])]
        self._rename()
        self.update_results()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save edges"), "edges.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Load edges"), "", "JSON (*.json)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.from_dict(json.load(f))

    # results -------------------------------------------------------------------

    def update_results(self):
        centre = None
        if self.centre_check.isChecked() and len(self.edges) >= 3:
            centre = LD.search_centre(self.edges, self.width, self.height)
        self.result = LD.check(self.edges, self.width, self.height, centre, self.tolerance.value(), self.click_sd.value())
        res = self.result
        self.list.clear()
        for i, (e, f) in enumerate(zip(self.edges, res.fits)):
            if not f.ok:
                self.list.addItem(f"{e.name}  {f.note}")
                continue
            flag = "  DISAGREES" if i in res.flagged else ""
            z = f", {res.z[i]:+.1f} sd from the others" if res.z and len(res.fits) > 1 else ""
            note = f" ({f.note})" if f.note else ""
            self.list.addItem(f"{e.name}  k = {f.k:+.4f} ± {f.sd:.4f}, bows {f.curvature_px:.1f} px{z}{flag}{note}")
        text = res.summary()
        if centre is not None:
            text += f"<br>Optical centre searched: ({centre[0]:.0f}, {centre[1]:.0f}), image centre ({self.width / 2:.0f}, {self.height / 2:.0f})."
        for n in res.notes:
            text += f"<br>{n}"
        if self.draft:
            text = self.tr(f"{len(self.draft)} point(s) on the new edge; Finish when done.") + "<br>" + text
        self.result_label.setText(text)
        self.redraw()

    # drawing -------------------------------------------------------------------

    def _add(self, item, z):
        item.setZValue(z)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _cross(self, p, color, s=3.0):
        for a, b in (((p[0] - s, p[1]), (p[0] + s, p[1])), ((p[0], p[1] - s), (p[0], p[1] + s))):
            item = QGraphicsLineItem(a[0], a[1], b[0], b[1])
            item.setPen(_pen(color, 1.5))
            self._add(item, 4)

    def _path(self, pts, color, dashed=False, width=2.0):
        path = QPainterPath()
        path.moveTo(float(pts[0][0]), float(pts[0][1]))
        for q in pts[1:]:
            path.lineTo(float(q[0]), float(q[1]))
        item = QGraphicsPathItem(path)
        item.setPen(_pen(color, width, dashed))
        self._add(item, 3)

    def redraw(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        res = self.result
        scale = float(np.hypot(self.width, self.height)) / 2
        for i, e in enumerate(self.edges):
            f = res.fits[i] if res else None
            color = WEAK if f is None or not f.ok else BAD if i in res.flagged else GOOD
            p = np.asarray(e.points, float)
            for q in p:
                self._cross(q, color)
            if f is not None and f.ok:
                self._path(_curve(p, f.k, res.centre, scale), color)
                if len(res.fits) > 1:
                    self._path(_curve(p, res.k, res.centre, scale), COMMON, dashed=True, width=1.5)
            label = QGraphicsSimpleTextItem(e.name)
            label.setBrush(color)
            label.setPos(p[0][0] + 6, p[0][1] - 18)
            label.setFlag(QGraphicsSimpleTextItem.ItemIgnoresTransformations)
            self._add(label, 5)
        for q in self.draft:
            self._cross(q, DRAFT, 2.0)
        if res is not None:
            self._cross(res.centre, COMMON, 8.0)
