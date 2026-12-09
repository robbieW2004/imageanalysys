"""Interactive single view metrology: heights of objects standing on the ground.

The user marks the horizon (two points), optionally vertical edges (for the
vertical vanishing point of a tilted camera) and the base and top of
objects. Heights come out in units of the camera height, or in metres once
one object's height is known; objects outside an expected range (people:
about 1.5 to 2.05 m) are marked. The math lives in
``gui.sherloq_app.core.heights``.
"""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsLineItem,
    QGraphicsSimpleTextItem,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import heights as H
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget

HORIZON = QColor(255, 220, 0)
VERTICAL = QColor(0, 200, 255)
GOOD = QColor(0, 220, 120)
BAD = QColor(255, 40, 40)
REF = QColor(255, 150, 0)


class HeightsWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.height_px, self.width_px = image.shape[:2]
        w, h = self.width_px, self.height_px
        self.horizon = [(0.0, h * 0.4), (float(w), h * 0.4)]
        self.horizon_set = False
        self.verticals: list[tuple] = []
        self.items: list[H.Measure] = []
        self.results: list[H.Result] = []
        self.flagged: list[int] = []
        self.pending = None
        self.overlay = []

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)

        modes = QGroupBox(self.tr("Mark"))
        self.mode_horizon = QPushButton(self.tr("Horizon"))
        self.mode_horizon.setToolTip(self.tr("Two points on the horizon (eye level: where the ground's parallel lines meet)"))
        self.mode_vertical = QPushButton(self.tr("Vertical Edge"))
        self.mode_vertical.setToolTip(self.tr("Both ends of an edge that is vertical in the scene; two or more for a tilted camera"))
        self.mode_object = QPushButton(self.tr("Object"))
        self.mode_object.setToolTip(self.tr("Click where the object touches the ground, then its top straight above"))
        self.group = QButtonGroup(self)
        self.group.setExclusive(False)
        row = QHBoxLayout(modes)
        for b in (self.mode_horizon, self.mode_vertical, self.mode_object):
            b.setCheckable(True)
            self.group.addButton(b)
            row.addWidget(b)
        self.group.buttonToggled.connect(self._mode)

        settings = QGroupBox(self.tr("Scale and check"))
        self.ref_combo = QComboBox()
        self.ref_combo.setToolTip(self.tr("Object whose real height is known"))
        self.ref_height = QDoubleSpinBox()
        self.ref_height.setRange(0.01, 1000)
        self.ref_height.setDecimals(2)
        self.ref_height.setValue(1.75)
        self.ref_height.setSuffix(" m")
        self.check_range = QCheckBox(self.tr("Expected range"))
        self.check_range.setChecked(True)
        self.low = QDoubleSpinBox()
        self.high = QDoubleSpinBox()
        for s, v in ((self.low, 1.5), (self.high, 2.05)):
            s.setRange(0, 1000)
            s.setDecimals(2)
            s.setValue(v)
        self.tolerance = QSpinBox()
        self.tolerance.setRange(0, 30)
        self.tolerance.setValue(2)
        self.tolerance.setSuffix(" px")
        self.tolerance.setToolTip(self.tr("Click accuracy; sets the uncertainty"))
        grid = QVBoxLayout(settings)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel(self.tr("Reference:")))
        r1.addWidget(self.ref_combo, 1)
        r1.addWidget(self.ref_height)
        r2 = QHBoxLayout()
        r2.addWidget(self.check_range)
        r2.addWidget(self.low)
        r2.addWidget(QLabel("to"))
        r2.addWidget(self.high)
        r3 = QHBoxLayout()
        r3.addWidget(QLabel(self.tr("Click accuracy:")))
        r3.addWidget(self.tolerance)
        r3.addStretch()
        for r in (r1, r2, r3):
            grid.addLayout(r)
        for wdg in (self.ref_height, self.low, self.high, self.tolerance):
            wdg.valueChanged.connect(self.update_results)
        self.ref_combo.currentIndexChanged.connect(self.update_results)
        self.check_range.toggled.connect(self.update_results)

        self.list = QListWidget()
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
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
                "Mark the horizon first: with a level camera it is the height of the lens, where the floor's "
                "parallel lines meet. Objects must stand on the same flat ground; for people, click between the "
                "feet and the top of the head. Without a reference, heights are in units of the camera height "
                "(an object as tall as the camera reaches the horizon)."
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
        main = QHBoxLayout(self)
        main.addWidget(self.view, 1)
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
        self.pending = None
        self.redraw()

    def _on_click(self, x, y):
        button = next((b for b in self.group.buttons() if b.isChecked()), None)
        if button is None:
            return
        if self.pending is None:
            self.pending = (float(x), float(y))
            self.redraw()
            return
        first, second = self.pending, (float(x), float(y))
        self.pending = None
        if button is self.mode_horizon:
            self.horizon = [first, second]
            self.horizon_set = True
        elif button is self.mode_vertical:
            self.verticals.append((first, second))
        else:
            self.items.append(H.Measure(first, second, f"#{len(self.items) + 1}"))
        self.update_results()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.pending = None
            self.redraw()
        super().keyPressEvent(event)

    def _delete(self):
        i = self.list.currentRow()
        if 0 <= i < len(self.items):
            del self.items[i]
            for k, it in enumerate(self.items):
                it.name = f"#{k + 1}"
        elif self.verticals:
            self.verticals.pop()
        self.update_results()

    def _clear(self):
        self.items.clear()
        self.verticals.clear()
        self.horizon_set = False
        self.pending = None
        self.update_results()

    def to_dict(self) -> dict:
        return {
            "image_size": [self.width_px, self.height_px],
            "horizon": [list(p) for p in self.horizon] if self.horizon_set else None,
            "verticals": [[list(a), list(b)] for a, b in self.verticals],
            "objects": [{"base": list(it.base), "top": list(it.top)} for it in self.items],
            "reference": self.ref_combo.currentIndex() - 1,
            "reference_height": self.ref_height.value(),
        }

    def from_dict(self, data: dict):
        if data.get("horizon"):
            self.horizon = [tuple(p) for p in data["horizon"]]
            self.horizon_set = True
        self.verticals = [(tuple(a), tuple(b)) for a, b in data.get("verticals", [])]
        self.items = [H.Measure(tuple(o["base"]), tuple(o["top"]), f"#{k + 1}") for k, o in enumerate(data.get("objects", []))]
        self.ref_height.setValue(float(data.get("reference_height", 1.75)))
        self.update_results()
        self.ref_combo.setCurrentIndex(int(data.get("reference", -1)) + 1)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save heights"), "heights.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Load heights"), "", "JSON (*.json)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.from_dict(json.load(f))

    # results -------------------------------------------------------------------

    def _refresh_reference(self):
        current = self.ref_combo.currentIndex()
        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        self.ref_combo.addItem(self.tr("none (camera height units)"))
        for it in self.items:
            self.ref_combo.addItem(it.name)
        self.ref_combo.setCurrentIndex(current if 0 <= current <= len(self.items) else 0)
        self.ref_combo.blockSignals(False)

    def update_results(self):
        self._refresh_reference()
        ref = self.ref_combo.currentIndex() - 1
        scene = H.Scene(tuple(self.horizon), list(self.verticals), float(self.tolerance.value()))
        self.results = H.measure(scene, self.items, ref if ref >= 0 else None, self.ref_height.value())
        metric = ref >= 0 and bool(self.results) and self.results[ref].valid
        self.flagged = (
            H.outliers(self.results, self.low.value(), self.high.value(), True)
            if metric and self.check_range.isChecked()
            else []
        )
        self.list.clear()
        for i, (it, r) in enumerate(zip(self.items, self.results)):
            if not r.valid:
                text = f"{it.name}  invalid: {r.note}"
            elif metric:
                tag = "  reference" if i == ref else "  OUTSIDE RANGE" if i in self.flagged else ""
                text = f"{it.name}  {r.height:.2f} ± {r.height_sd:.2f} m{tag}"
            else:
                text = f"{it.name}  {r.relative:.2f} ± {r.relative_sd:.2f} camera heights"
            self.list.addItem(text)
        if not self.horizon_set:
            text = self.tr("Mark the horizon first (button Horizon, then two clicks).")
        elif not self.items:
            text = self.tr("Mark objects: Object, then click the base and the top.")
        elif not metric:
            text = self.tr("Choose a reference object of known height to get metres.")
        elif self.flagged:
            names = ", ".join(self.items[i].name for i in self.flagged)
            text = (
                f"<b>{names} outside {self.low.value():.2f} to {self.high.value():.2f} m</b>. A person pasted at "
                "the wrong scale or position comes out too tall or too short; so does one standing on a step, "
                "sitting, leaning or not on the marked ground."
            )
        else:
            text = f"All objects within {self.low.value():.2f} to {self.high.value():.2f} m."
        vert = (
            f" Vertical vanishing point from {len(self.verticals)} edges."
            if len(self.verticals) >= 2
            else " Camera assumed level (mark two vertical edges otherwise)."
        )
        self.result.setText(text + vert)
        self.redraw()

    # drawing -------------------------------------------------------------------

    def _line(self, a, b, color, width=2.0, dashed=False, z=2):
        item = QGraphicsLineItem(float(a[0]), float(a[1]), float(b[0]), float(b[1]))
        item.setPen(_pen(color, width, dashed))
        item.setZValue(z)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _text(self, x, y, text, color):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(color)
        item.setPos(float(x) + 6, float(y) - 6)
        item.setFlag(QGraphicsSimpleTextItem.ItemIgnoresTransformations)
        item.setZValue(5)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _cross(self, p, color, r=4):
        self._line((p[0] - r, p[1]), (p[0] + r, p[1]), color, 2.0, z=3)
        self._line((p[0], p[1] - r), (p[0], p[1] + r), color, 2.0, z=3)

    def redraw(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        if self.horizon_set:
            (x1, y1), (x2, y2) = self.horizon
            if abs(x2 - x1) > 1e-6:
                k = (y2 - y1) / (x2 - x1)
                self._line((0, y1 - k * x1), (self.width_px, y1 + k * (self.width_px - x1)), HORIZON, 1.5, True, 1)
            self._cross(self.horizon[0], HORIZON)
            self._cross(self.horizon[1], HORIZON)
        for a, b in self.verticals:
            self._line(a, b, VERTICAL, 2.0)
        ref = self.ref_combo.currentIndex() - 1
        for i, (it, r) in enumerate(zip(self.items, self.results)):
            color = REF if i == ref else BAD if (i in self.flagged or not r.valid) else GOOD
            self._line(it.base, it.top, color, 2.5, z=3)
            self._cross(it.base, color)
            self._cross(it.top, color)
            if r.valid:
                label = f"{it.name} {r.height:.2f} m" if r.height is not None else f"{it.name} {r.relative:.2f}"
            else:
                label = f"{it.name} ?"
            self._text(*it.top, label, color)
        if self.pending is not None:
            self._cross(self.pending, VERTICAL, 6)
