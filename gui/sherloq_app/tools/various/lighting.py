"""Interactive light direction check from the shading along object outlines.

The user clicks points along the outline of smooth matte objects (where the
surface turns away from the camera). For each outline the tool fits the
light direction in the image plane and draws it as an arrow; outlines whose
light disagrees with the others are marked. The math lives in
``gui.sherloq_app.core.lighting``.
"""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QGraphicsLineItem,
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

from gui.sherloq_app.core import lighting as LT
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget

GOOD = QColor(0, 220, 120)
BAD = QColor(255, 40, 40)
WEAK = QColor(170, 170, 170)
DRAFT = QColor(0, 200, 255)
REFERENCE = QColor(255, 220, 0)


class LightingWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.gray = LT._luminance(image)
        self.height, self.width = image.shape[:2]
        self.contours: list[LT.Contour] = []
        self.estimates: list[LT.LightEstimate] = []
        self.check = None
        self.draft: list[tuple[float, float]] = []
        self.overlay = []

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)

        box = QGroupBox(self.tr("Object outlines"))
        self.add_button = QPushButton(self.tr("Add Outline"))
        self.add_button.setCheckable(True)
        self.add_button.setToolTip(
            self.tr("Click points along the outline of a smooth matte object, then press Finish (or Enter).")
        )
        self.add_button.toggled.connect(self._mode)
        self.finish_button = QPushButton(self.tr("Finish"))
        self.finish_button.clicked.connect(self._finish)
        self.flip_button = QPushButton(self.tr("Flip Side"))
        self.flip_button.setToolTip(self.tr("The object lies on the other side of the selected outline"))
        self.flip_button.clicked.connect(self._flip)
        self.tolerance = QSpinBox()
        self.tolerance.setRange(5, 90)
        self.tolerance.setValue(int(LT.TOLERANCE))
        self.tolerance.setSuffix("°")
        self.tolerance.setToolTip(self.tr("Angle beyond which an outline's light disagrees (plus twice its own uncertainty)"))
        self.tolerance.valueChanged.connect(self.update_results)
        self.list = QListWidget()
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        row = QHBoxLayout()
        row.addWidget(self.add_button)
        row.addWidget(self.finish_button)
        row.addWidget(self.flip_button)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel(self.tr("Tolerance:")))
        row2.addWidget(self.tolerance)
        row2.addStretch()
        lay = QVBoxLayout(box)
        lay.addLayout(row)
        lay.addLayout(row2)
        lay.addWidget(self.list)
        lay.addWidget(self.result)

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
                "Trace where a rounded object meets the background (a face's cheek, an arm, a ball, a bottle), "
                "covering at least a quarter turn of the outline. Avoid shiny, textured or patterned surfaces, "
                "hair and cast shadows. Ticks show where brightness is read: they must point into the object; "
                "use Flip Side if not. Arrows point towards the light (image plane only)."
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
        scroll.setMaximumWidth(420)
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
        if len(self.draft) >= 3:
            self.contours.append(LT.Contour(list(self.draft)))
        self.draft = []
        self.update_results()

    def _selected(self) -> int:
        row = self.list.currentRow()
        return row if 0 <= row < len(self.contours) else -1

    def _flip(self):
        i = self._selected()
        if i >= 0:
            self.contours[i].flip = not self.contours[i].flip
            self.update_results()
            self.list.setCurrentRow(i)

    def _delete(self):
        i = self._selected()
        if i >= 0:
            del self.contours[i]
            self.update_results()

    def _clear(self):
        self.contours.clear()
        self.draft = []
        self.update_results()

    def to_dict(self) -> dict:
        return {
            "image_size": [self.width, self.height],
            "outlines": [{"points": [list(p) for p in c.points], "flip": c.flip} for c in self.contours],
        }

    def from_dict(self, data: dict):
        self.contours = [LT.Contour([tuple(p) for p in o["points"]], bool(o.get("flip"))) for o in data.get("outlines", [])]
        self.update_results()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save outlines"), "outlines.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Load outlines"), "", "JSON (*.json)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.from_dict(json.load(f))

    # results -------------------------------------------------------------------

    def update_results(self):
        self.estimates = [LT.estimate(self.image, c, self.gray) for c in self.contours]
        self.check = LT.consistency(self.estimates, float(self.tolerance.value()))
        self.list.clear()
        for i, e in enumerate(self.estimates):
            if not e.ok:
                text = f"#{i + 1}  unusable: {e.note}"
            else:
                flag = "  DISAGREES" if i in self.check.outliers else ""
                text = f"#{i + 1}  light at {e.angle:.0f}° ± {e.sigma:.0f}°, span {e.span:.0f}°, fit error {e.residual:.1f}{flag}"
            self.list.addItem(text)
        self._summary()
        self.redraw()

    def _summary(self):
        usable = [e for e in self.estimates if e.ok]
        if not self.contours:
            text = self.tr("Press Add Outline and click along the edge of a rounded object.")
        elif len(usable) < 2:
            text = self.tr("Trace at least two objects to compare their light.")
        elif self.check.consistent:
            text = (
                f"<b>All {len(usable)} usable outlines agree</b>: light from about {self.check.reference:.0f}° "
                f"(0° = right, 90° = top) within {self.check.tolerance:.0f}°."
            )
        else:
            bad = ", ".join(f"#{i + 1}" for i in self.check.outliers)
            text = (
                f"<b>Outline(s) {bad} disagree</b> with the common light at about {self.check.reference:.0f}°. "
                "An object pasted from another photo usually keeps its own light; check the tracing and the "
                "surface (shiny, textured or lit by a nearby lamp) before concluding."
            )
        self.result.setText(text)

    # drawing -------------------------------------------------------------------

    def _line(self, a, b, color, width=2.0, dashed=False, z=2):
        item = QGraphicsLineItem(float(a[0]), float(a[1]), float(b[0]), float(b[1]))
        item.setPen(_pen(color, width, dashed))
        item.setZValue(z)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _arrow(self, start, direction, length, color, dashed=False):
        start = np.asarray(start, float)
        end = start + direction * length
        self._line(start, end, color, 3.0, dashed, 4)
        for turn in (150, -150):
            a = np.radians(turn)
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            self._line(end, end + rot @ direction * length * 0.25, color, 3.0, False, 4)

    def redraw(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        length = 0.08 * float(np.hypot(self.width, self.height))
        for i, (c, e) in enumerate(zip(self.contours, self.estimates)):
            color = WEAK if not e.ok else BAD if i in self.check.outliers else GOOD
            pts = c.points
            for a, b in zip(pts[:-1], pts[1:]):
                self._line(a, b, color, 2.5)
            if len(e.samples):  # where brightness is read
                step = max(1, len(e.samples) // 12)
                for p, n in zip(e.samples[::step], e.directions[::step]):
                    q = p - n * LT.INNER[-1]
                    self._line(p, q, color, 1.0)
            if e.ok:
                centre = np.mean(np.asarray(pts, float), 0)
                self._arrow(centre, e.vector(), length, color)
                if self.check.reference is not None and i in self.check.outliers:
                    a = np.radians(self.check.reference)
                    self._arrow(centre, np.array([np.cos(a), -np.sin(a)]), length * 0.8, REFERENCE, True)
        for a, b in zip(self.draft[:-1], self.draft[1:]):
            self._line(a, b, DRAFT, 2.0, True)
        for p in self.draft:
            self._line((p[0] - 3, p[1]), (p[0] + 3, p[1]), DRAFT, 2.0)
            self._line((p[0], p[1] - 3), (p[0], p[1] + 3), DRAFT, 2.0)
