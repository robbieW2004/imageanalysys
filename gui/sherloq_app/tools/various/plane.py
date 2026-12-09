"""Interactive plane rectification: straight-on view, measurements and
perspective check of a plane from one rectangle of known size.

The user clicks the four corners of a rectangle on a plane (first two:
along its width), enters its size (or only its width: the height is then
estimated), and gets a rectified view of the plane, real distances between
points on it and a test of whether other outlines that should be rectangles
on that plane (text boxes, posters, labels) follow its perspective. The math
lives in ``gui.sherloq_app.core.plane``.
"""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
    QGraphicsSimpleTextItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import intrinsics
from gui.sherloq_app.core import plane as P
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import DynamicView

RECT = QColor(0, 200, 255)
GRID = QColor(255, 255, 0, 110)
MEASURE = QColor(0, 230, 120)
GOOD = QColor(255, 200, 0)
BAD = QColor(255, 40, 40)
UNITS = ["m", "cm", "mm", "in", "ft", "units"]


class PlaneWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.height_px, self.width_px = image.shape[:2]
        self.corners: list[tuple] = []
        self.measures: list[tuple] = []
        self.quads: list[list[tuple]] = []
        self.pending: list[tuple] = []
        self.solution = None
        self.rectified = None
        self.distances = []
        self.checks = []
        self.overlay, self.overlay_rect = [], []
        f35 = intrinsics.read_f35(filename) if filename else None
        self.exif_focal = intrinsics.expected_focal(f35, self.width_px, self.height_px)

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)
        self.rect_view = DynamicView(np.zeros((8, 8, 3), np.uint8))

        modes = QGroupBox(self.tr("Mark"))
        self.mode_rect = QPushButton(self.tr("Rectangle"))
        self.mode_rect.setToolTip(self.tr("Four corners of a rectangle on the plane, in order around it; the first two span its width"))
        self.mode_measure = QPushButton(self.tr("Measure"))
        self.mode_measure.setToolTip(self.tr("Two points on the plane: their real distance"))
        self.mode_check = QPushButton(self.tr("Check Rectangle"))
        self.mode_check.setToolTip(self.tr("Four corners of something that should be a rectangle on the same plane (text box, poster, label)"))
        self.group = QButtonGroup(self)
        self.group.setExclusive(False)
        row = QHBoxLayout(modes)
        for b in (self.mode_rect, self.mode_measure, self.mode_check):
            b.setCheckable(True)
            self.group.addButton(b)
            row.addWidget(b)
        self.group.buttonToggled.connect(self._mode)

        settings = QGroupBox(self.tr("Rectangle size"))
        self.width_spin = QDoubleSpinBox()
        self.height_spin = QDoubleSpinBox()
        for s, v in ((self.width_spin, 1.0), (self.height_spin, 1.0)):
            s.setRange(0.001, 1e6)
            s.setDecimals(3)
            s.setValue(v)
        self.units = QComboBox()
        self.units.addItems(UNITS)
        self.height_known = QCheckBox(self.tr("Height known"))
        self.height_known.setChecked(True)
        self.height_known.setToolTip(self.tr("Untick to estimate the height from the perspective (square pixels, centred lens)"))
        self.use_exif = QCheckBox(self.tr("Use EXIF focal length"))
        self.use_exif.setEnabled(self.exif_focal is not None)
        self.use_exif.setChecked(self.exif_focal is not None)
        self.use_exif.setToolTip(
            self.tr("For the height estimate; otherwise the focal length is estimated from the rectangle itself")
            if self.exif_focal
            else self.tr("No 35 mm equivalent focal length in EXIF")
        )
        self.tolerance = QSpinBox()
        self.tolerance.setRange(0, 30)
        self.tolerance.setValue(2)
        self.tolerance.setSuffix(" px")
        self.tolerance.setToolTip(self.tr("Click accuracy; sets the uncertainty"))
        self.margin = QSpinBox()
        self.margin.setRange(0, 300)
        self.margin.setValue(25)
        self.margin.setSuffix(" %")
        self.margin.setToolTip(self.tr("How much of the plane around the rectangle the straight-on view shows"))
        self.grid = QCheckBox(self.tr("Grid"))
        self.grid.setChecked(True)
        self.grid.setToolTip(self.tr("Draw a grid on the plane: lines on the plane must follow it"))
        lay = QVBoxLayout(settings)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel(self.tr("Width:")))
        r1.addWidget(self.width_spin)
        r1.addWidget(self.units)
        r2 = QHBoxLayout()
        r2.addWidget(self.height_known)
        r2.addWidget(self.height_spin)
        r3 = QHBoxLayout()
        r3.addWidget(self.use_exif)
        r4 = QHBoxLayout()
        r4.addWidget(QLabel(self.tr("Click accuracy:")))
        r4.addWidget(self.tolerance)
        r4.addWidget(QLabel(self.tr("Margin:")))
        r4.addWidget(self.margin)
        r4.addWidget(self.grid)
        for r in (r1, r2, r3, r4):
            lay.addLayout(r)
        for w in (self.width_spin, self.height_spin, self.tolerance, self.margin):
            w.valueChanged.connect(self.update_results)
        for w in (self.height_known, self.use_exif, self.grid):
            w.toggled.connect(self.update_results)
        self.units.currentIndexChanged.connect(self.update_results)

        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        delete = QPushButton(self.tr("Delete Last"))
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
                "Use a real rectangle of known size on a flat surface: a sheet of paper (A4: 0.297 x 0.210 m), a "
                "license plate (EU: 0.520 x 0.110 m), a door, a tile. Measurements are valid only for points on the "
                "same plane. Lens distortion bends the plane near the frame border."
            )
        )
        help_label.setWordWrap(True)

        panel = QVBoxLayout()
        panel.addWidget(modes)
        panel.addWidget(settings)
        panel.addWidget(self.list, 1)
        panel.addWidget(self.result)
        panel.addLayout(buttons)
        panel.addWidget(help_label)
        side = QWidget()
        side.setLayout(panel)
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(430)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        split.addWidget(self.rect_view)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([1000, 1000])
        main = QHBoxLayout(self)
        main.addWidget(split, 1)
        main.addWidget(scroll)
        self.update_results()

    # interaction ---------------------------------------------------------------

    def _mode(self, button, on):
        if on:
            for b in self.group.buttons():
                if b is not button and b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
        self.pending = []
        self.redraw()

    def _needed(self, button) -> int:
        return 2 if button is self.mode_measure else 4

    def _on_click(self, x, y):
        button = next((b for b in self.group.buttons() if b.isChecked()), None)
        if button is None:
            return
        self.pending.append((float(x), float(y)))
        if len(self.pending) < self._needed(button):
            self.redraw()
            return
        pts, self.pending = self.pending, []
        if button is self.mode_rect:
            self.corners = pts
        elif button is self.mode_measure:
            self.measures.append(tuple(pts))
        else:
            self.quads.append(pts)
        self.update_results()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.pending = []
            self.redraw()
        super().keyPressEvent(event)

    def _delete(self):
        if self.pending:
            self.pending = []
        elif self.quads:
            self.quads.pop()
        elif self.measures:
            self.measures.pop()
        else:
            self.corners = []
        self.update_results()

    def _clear(self):
        self.corners, self.measures, self.quads, self.pending = [], [], [], []
        self.update_results()

    def to_dict(self) -> dict:
        return {
            "image_size": [self.width_px, self.height_px],
            "corners": [list(p) for p in self.corners],
            "width": self.width_spin.value(),
            "height": self.height_spin.value() if self.height_known.isChecked() else None,
            "units": self.units.currentText(),
            "measures": [[list(a), list(b)] for a, b in self.measures],
            "checks": [[list(p) for p in q] for q in self.quads],
        }

    def from_dict(self, data: dict):
        self.corners = [tuple(p) for p in data.get("corners", [])]
        self.width_spin.setValue(float(data.get("width", 1.0)))
        if data.get("height") is None:
            self.height_known.setChecked(False)
        else:
            self.height_known.setChecked(True)
            self.height_spin.setValue(float(data["height"]))
        if data.get("units") in UNITS:
            self.units.setCurrentIndex(UNITS.index(data["units"]))
        self.measures = [(tuple(a), tuple(b)) for a, b in data.get("measures", [])]
        self.quads = [[tuple(p) for p in q] for q in data.get("checks", [])]
        self.update_results()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save plane"), "plane.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Load plane"), "", "JSON (*.json)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.from_dict(json.load(f))

    # results -------------------------------------------------------------------

    def plane(self) -> P.Plane | None:
        if len(self.corners) != 4:
            return None
        return P.Plane(
            np.asarray(self.corners, float),
            self.width_spin.value(),
            self.height_spin.value() if self.height_known.isChecked() else None,
            float(self.tolerance.value()),
            self.exif_focal if self.use_exif.isChecked() else None,
            (self.width_px, self.height_px),
        )

    def update_results(self):
        self.height_spin.setEnabled(self.height_known.isChecked())
        unit = self.units.currentText()
        pl = self.plane()
        self.solution = P.solve(pl) if pl is not None else None
        self.distances, self.checks = [], []
        self.list.clear()
        if self.solution is None:
            self.result.setText(self.tr("Click Rectangle, then the four corners of a rectangle of known size."))
            self.rectified = None
            self.rect_view.set_image(np.zeros((8, 8, 3), np.uint8))
            self.redraw()
            return
        if not self.solution.ok:
            self.result.setText(" ".join(self.solution.notes))
            self.rectified = None
            self.redraw()
            return
        s = self.solution
        for k, (a, b) in enumerate(self.measures):
            d = P.measure(pl, a, b, seed=k)
            self.distances.append(d)
            self.list.addItem(f"Distance #{k + 1}  {d.value:.3f} ± {d.sd:.3f} {unit}")
        for k, q in enumerate(self.quads):
            c = P.check_rectangle(pl, q, seed=100 + k)
            self.checks.append(c)
            self.list.addItem(f"Rectangle #{k + 1}  " + (c.summary() if c else "?"))
        parts = []
        if s.estimated_height:
            sd = f" ± {s.height_sd:.3f}" if s.height_sd is not None else ""
            src = "EXIF focal length" if pl.focal is not None else f"focal length {s.focal:.0f} px estimated from the rectangle"
            parts.append(f"Estimated height {s.height:.3f}{sd} {unit} (aspect {s.width / s.height:.3f}, {src}).")
        bad = [k + 1 for k, c in enumerate(self.checks) if c and c.flagged]
        if bad:
            parts.append(
                "<b style='color:#d00'>Rectangle "
                + ", ".join(f"#{k}" for k in bad)
                + " does not follow the plane's perspective</b>: pasted or redrawn text and graphics often do not; "
                "so do outlines that are not rectangles or not on this plane."
            )
        elif self.checks:
            parts.append("Every checked rectangle follows the plane's perspective.")
        parts.extend(s.notes)
        self.result.setText(" ".join(parts) if parts else self.tr("Plane rectified."))
        self.rectified = P.rectify(self.image, s, self.margin.value() / 100.0)
        self.rect_view.set_image(self.rectified.image)
        self.rect_view.zoom_fit()
        self.redraw()

    # drawing -------------------------------------------------------------------

    def _line(self, view, store, a, b, color, width=2.0, dashed=False, z=2):
        item = QGraphicsLineItem(float(a[0]), float(a[1]), float(b[0]), float(b[1]))
        item.setPen(_pen(color, width, dashed))
        item.setZValue(z)
        view.scene.addItem(item)
        store.append(item)

    def _text(self, view, store, p, text, color):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(color)
        item.setPos(float(p[0]) + 6, float(p[1]) - 6)
        item.setFlag(QGraphicsSimpleTextItem.ItemIgnoresTransformations)
        item.setZValue(5)
        view.scene.addItem(item)
        store.append(item)

    def _poly(self, view, store, pts, color, width=2.0):
        item = QGraphicsPolygonItem(QPolygonF([QPointF(float(x), float(y)) for x, y in pts]))
        item.setPen(_pen(color, width))
        item.setBrush(QBrush(Qt.NoBrush))
        item.setZValue(3)
        view.scene.addItem(item)
        store.append(item)

    def redraw(self):
        for view, store in ((self.view, self.overlay), (self.rect_view, self.overlay_rect)):
            for item in store:
                view.scene.removeItem(item)
            store.clear()
        s, r = self.solution, self.rectified
        ok = s is not None and s.ok
        if ok and self.grid.isChecked():
            for a, b in P.grid_lines(s, 10, self.margin.value() / 100.0):
                self._line(self.view, self.overlay, a, b, GRID, 1.0, z=1)
        if len(self.corners) == 4:
            self._poly(self.view, self.overlay, self.corners, RECT, 2.5)
            self._text(self.view, self.overlay, self.corners[0], "1", RECT)
            self._text(self.view, self.overlay, self.corners[1], "2", RECT)
        for k, (a, b) in enumerate(self.measures):
            self._line(self.view, self.overlay, a, b, MEASURE, 2.5, z=3)
            label = f"#{k + 1}"
            if k < len(self.distances):
                label += f" {self.distances[k].value:.3f} {self.units.currentText()}"
            self._text(self.view, self.overlay, b, label, MEASURE)
        for k, q in enumerate(self.quads):
            color = BAD if k < len(self.checks) and self.checks[k] and self.checks[k].flagged else GOOD
            self._poly(self.view, self.overlay, q, color)
            self._text(self.view, self.overlay, q[0], f"R{k + 1}", color)
        for p in self.pending:
            self._line(self.view, self.overlay, (p[0] - 5, p[1]), (p[0] + 5, p[1]), RECT, 2, z=4)
            self._line(self.view, self.overlay, (p[0], p[1] - 5), (p[0], p[1] + 5), RECT, 2, z=4)
        if ok and r is not None:
            out = r.to_output(P.UNIT * [s.width, s.height])
            self._poly(self.rect_view, self.overlay_rect, out, RECT, 1.5)
            for k, (a, b) in enumerate(self.measures):
                pa, pb = r.to_output(s.to_plane(np.array([a, b], float)))
                self._line(self.rect_view, self.overlay_rect, pa, pb, MEASURE, 2.0, z=3)
            for k, q in enumerate(self.quads):
                color = BAD if k < len(self.checks) and self.checks[k] and self.checks[k].flagged else GOOD
                self._poly(self.rect_view, self.overlay_rect, r.to_output(s.to_plane(np.asarray(q, float))), color)
