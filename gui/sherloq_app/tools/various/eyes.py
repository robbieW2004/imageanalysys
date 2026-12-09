"""Interactive light check from the specular highlights on the eyes.

For every eye the user clicks points on the iris edge (limbus), presses
Finish, then clicks the centre of the light's reflection. The tool gives the
3D light direction of each eye and marks eyes that disagree with the rest.
The math lives in ``gui.sherloq_app.core.eyes``.
"""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QGraphicsEllipseItem,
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

from gui.sherloq_app.core import eyes as EY
from gui.sherloq_app.tools.various.geometry import AnnotationView, _pen
from gui.sherloq_app.ui.tools import ToolWidget

GOOD = QColor(0, 220, 120)
BAD = QColor(255, 40, 40)
WEAK = QColor(170, 170, 170)
DRAFT = QColor(0, 200, 255)


class EyesWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.eyes: list[EY.Eye] = []
        self.lights: list[EY.EyeLight] = []
        self.check = None
        self.draft: list[tuple[float, float]] = []
        self.waiting_highlight = False
        self.overlay = []

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)

        box = QGroupBox(self.tr("Eyes"))
        self.add_button = QPushButton(self.tr("Add Eye"))
        self.add_button.setCheckable(True)
        self.add_button.setToolTip(
            self.tr("Click 5 or more points on the iris edge, press Finish (or Enter), then click the highlight centre")
        )
        self.add_button.toggled.connect(self._mode)
        self.finish_button = QPushButton(self.tr("Finish Iris"))
        self.finish_button.clicked.connect(self._finish)
        self.tolerance = QSpinBox()
        self.tolerance.setRange(5, 90)
        self.tolerance.setValue(int(EY.TOLERANCE))
        self.tolerance.setSuffix("°")
        self.tolerance.valueChanged.connect(self.update_results)
        self.list = QListWidget()
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        row = QHBoxLayout()
        row.addWidget(self.add_button)
        row.addWidget(self.finish_button)
        row.addWidget(QLabel(self.tr("Tolerance:")))
        row.addWidget(self.tolerance)
        lay = QVBoxLayout(box)
        lay.addLayout(row)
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
                "Zoom in on each eye. Click around the visible iris edge (where the coloured iris meets the white), "
                "skipping parts hidden by the eyelids, then the centre of the brightest reflection of the main light. "
                "Use the same light's reflection in every eye. Accuracy needs large eyes (iris radius of 20 pixels or "
                "more); arrows show the light direction in the image plane, the list gives its elevation towards the "
                "camera."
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
        scroll.setMaximumWidth(430)
        main = QHBoxLayout(self)
        main.addWidget(self.view, 1)
        main.addWidget(scroll)
        self.update_results()

    # interaction ---------------------------------------------------------------

    def _mode(self, on):
        if not on:
            self.draft = []
            self.waiting_highlight = False
        self.redraw()

    def _on_click(self, x, y):
        if not self.add_button.isChecked():
            return
        if self.waiting_highlight and self.eyes:
            self.eyes[-1].highlight = (float(x), float(y))
            self.waiting_highlight = False
            self.update_results()
            return
        self.draft.append((float(x), float(y)))
        self.redraw()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._finish()
        elif event.key() == Qt.Key_Escape:
            self.draft = []
            self.waiting_highlight = False
            self.redraw()
        super().keyPressEvent(event)

    def _finish(self):
        if len(self.draft) >= 3:
            self.eyes.append(EY.Eye(list(self.draft), None, f"#{len(self.eyes) + 1}"))
            self.waiting_highlight = True
        self.draft = []
        self.update_results()

    def _delete(self):
        i = self.list.currentRow()
        if 0 <= i < len(self.eyes):
            del self.eyes[i]
            for k, e in enumerate(self.eyes):
                e.name = f"#{k + 1}"
            self.waiting_highlight = False
            self.update_results()

    def _clear(self):
        self.eyes.clear()
        self.draft = []
        self.waiting_highlight = False
        self.update_results()

    def to_dict(self) -> dict:
        return {
            "eyes": [
                {"limbus": [list(p) for p in e.limbus], "highlight": list(e.highlight) if e.highlight else None}
                for e in self.eyes
            ]
        }

    def from_dict(self, data: dict):
        self.eyes = [
            EY.Eye([tuple(p) for p in e["limbus"]], tuple(e["highlight"]) if e.get("highlight") else None, f"#{k + 1}")
            for k, e in enumerate(data.get("eyes", []))
        ]
        self.update_results()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save eyes"), "eyes.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Load eyes"), "", "JSON (*.json)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.from_dict(json.load(f))

    # results -------------------------------------------------------------------

    def update_results(self):
        self.lights = [EY.estimate(e) for e in self.eyes]
        self.check = EY.consistency(self.lights, float(self.tolerance.value()))
        self.list.clear()
        for i, (e, x) in enumerate(zip(self.eyes, self.lights)):
            if not x.ok:
                self.list.addItem(f"{e.name}  {x.note}")
                continue
            l = self.check.chosen[i] if self.check.chosen[i] is not None else x.candidates[0]
            az, el = EY.angles(l)
            flag = "  DISAGREES" if i in self.check.outliers else ""
            amb = " (tilted eye: closest of 2)" if len(x.candidates) > 1 else ""
            dev = self.check.deviation[i]
            dev_text = f", {dev:.0f}° from common" if np.isfinite(dev) else ""
            self.list.addItem(f"{e.name}  azimuth {az:.0f}°, elevation {el:.0f}°{dev_text}{amb}{flag}")
        usable = sum(x.ok for x in self.lights)
        if self.waiting_highlight:
            text = self.tr("Now click the centre of the highlight in this eye.")
        elif not self.eyes:
            text = self.tr("Press Add Eye and click around the iris edge of an eye.")
        elif usable < 2:
            text = self.tr("Mark at least two eyes (preferably of different people) to compare their light.")
        elif self.check.outliers:
            names = ", ".join(self.eyes[i].name for i in self.check.outliers)
            text = (
                f"<b>{names} disagree</b> with the common light by more than {self.check.tolerance:.0f}°. A face "
                "pasted from another photo keeps its own highlights; check the marking, the eye size and whether "
                "the same light is reflected first."
            )
        else:
            az, el = EY.angles(self.check.reference)
            text = f"<b>All {usable} eyes agree</b>: light at azimuth {az:.0f}°, elevation {el:.0f}°."
        self.result.setText(text)
        self.redraw()

    # drawing -------------------------------------------------------------------

    def _add(self, item, z):
        item.setZValue(z)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _line(self, a, b, color, width=2.0, dashed=False, z=2):
        item = QGraphicsLineItem(float(a[0]), float(a[1]), float(b[0]), float(b[1]))
        item.setPen(_pen(color, width, dashed))
        self._add(item, z)

    def redraw(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        for i, (e, x) in enumerate(zip(self.eyes, self.lights)):
            color = WEAK if not x.ok else BAD if i in self.check.outliers else GOOD
            if x.ellipse is not None:
                el = x.ellipse
                item = QGraphicsEllipseItem(-el.a, -el.b, 2 * el.a, 2 * el.b)
                item.setPos(QPointF(*el.centre))
                item.setRotation(el.angle)
                item.setPen(_pen(color, 1.5))
                self._add(item, 2)
                if x.ok:
                    l = self.check.chosen[i] if self.check.chosen[i] is not None else x.candidates[0]
                    d = np.array([l[0], -l[1]])
                    n = np.hypot(*d)
                    if n > 1e-6:
                        tip = np.array(el.centre) + d / n * el.a * 2.5 * max(n, 0.3)
                        self._line(el.centre, tip, color, 2.5, z=4)
                label = QGraphicsSimpleTextItem(e.name)
                label.setBrush(color)
                label.setPos(el.centre[0] + el.a, el.centre[1] - el.a)
                label.setFlag(QGraphicsSimpleTextItem.ItemIgnoresTransformations)
                self._add(label, 5)
            if e.highlight is not None:
                h = e.highlight
                self._line((h[0] - 3, h[1]), (h[0] + 3, h[1]), color, 1.5, z=4)
                self._line((h[0], h[1] - 3), (h[0], h[1] + 3), color, 1.5, z=4)
        for p in self.draft:
            self._line((p[0] - 2, p[1]), (p[0] + 2, p[1]), DRAFT, 1.5, z=4)
            self._line((p[0], p[1] - 2), (p[0], p[1] + 2), DRAFT, 1.5, z=4)
