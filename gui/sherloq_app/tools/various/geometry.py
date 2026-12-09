"""Interactive shadow and perspective consistency checks.

The user marks cast shadows (shadow point, then the object point casting it),
reflections in a flat mirror (reflected point, then the object point) and line segments that are parallel in the scene. The tool reports whether a
single light source explains every shadow and whether each set of lines meets
at one vanishing point. When the line sets follow perpendicular scene
directions, their vanishing points also give the camera's focal length and
optical centre, compared with the image centre and the EXIF focal length. The
math lives in ``gui.sherloq_app.core.geometry`` and
``gui.sherloq_app.core.intrinsics``.
"""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsEllipseItem,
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
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import geometry as geo
from gui.sherloq_app.core import intrinsics as cam
from gui.sherloq_app.core import sun
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import DynamicView

SET_COLORS = [QColor(0, 200, 255), QColor(255, 120, 255), QColor(255, 200, 0)]
SHADOW_COLOR = QColor(255, 230, 0)
BAD_COLOR = QColor(255, 40, 40)
FRONT_FILL = QColor(0, 220, 0, 60)
BEHIND_FILL = QColor(60, 120, 255, 60)
CAMERA_COLOR = QColor(255, 140, 0)
REFLECT_COLOR = QColor(120, 255, 220)
REFLECT_FILL = QColor(120, 255, 220, 50)


class AnnotationView(DynamicView):
    """Image view that emits clicks in image coordinates; dragging still pans."""

    clicked = Signal(float, float)

    def __init__(self, image, parent=None):
        super().__init__(image, parent)
        self._press = None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._press is not None:
            moved = event.position() - self._press
            if abs(moved.x()) + abs(moved.y()) < 4:
                p = self.mapToScene(event.position().toPoint())
                self.clicked.emit(p.x(), p.y())
            self._press = None
        super().mouseReleaseEvent(event)


def _pen(color, width=2.0, dashed=False):
    pen = QPen(color, width)
    pen.setCosmetic(True)  # constant width at any zoom
    if dashed:
        pen.setStyle(Qt.DashLine)
    return pen


class GeometryWidget(ToolWidget):
    def __init__(self, image, filename=None, parent=None):
        super().__init__(parent)
        self.image = image
        self.filename = filename
        self.height, self.width = image.shape[:2]
        self.shadows: list[geo.ShadowConstraint] = []
        self.reflections: list[geo.ShadowConstraint] = []  # shadow = reflected point, obj = object point
        self.reflect_check = None
        self.segments: dict[int, list[geo.Segment]] = {0: [], 1: [], 2: []}
        self.pending = None  # first click of the constraint being placed
        self.overlay = []
        self.last_list = None  # list the user clicked last, for Delete Selected

        self.view = AnnotationView(image)
        self.view.clicked.connect(self._on_click)

        # shadows panel
        shadow_box = QGroupBox("Cast shadows")
        self.add_shadow = QPushButton("Add Shadow")
        self.add_shadow.setCheckable(True)
        self.add_shadow.setToolTip("Click a shadow point, then the object point that casts it.")
        self.add_shadow.toggled.connect(lambda on: self._mode_changed(self.add_shadow, on))
        self.shadow_tol = QSpinBox()
        self.shadow_tol.setRange(1, 100)
        self.shadow_tol.setValue(5)
        self.shadow_tol.setSuffix(" px")
        self.shadow_tol.setToolTip("How far off the object point may be (sets the wedge width).")
        self.shadow_tol.valueChanged.connect(self._tolerance_changed)
        self.show_region = QCheckBox("Show possible light positions")
        self.show_region.setChecked(True)
        self.show_region.toggled.connect(self.redraw)
        self.shadow_list = QListWidget()
        self.shadow_list.itemClicked.connect(lambda _: setattr(self, "last_list", "shadow"))
        self.shadow_result = QLabel()
        self.shadow_result.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.add_shadow)
        row.addWidget(QLabel("Tolerance:"))
        row.addWidget(self.shadow_tol)
        sl = QVBoxLayout(shadow_box)
        sl.addLayout(row)
        sl.addWidget(self.show_region)
        sl.addWidget(self.shadow_list)
        sl.addWidget(self.shadow_result)

        # reflections panel
        reflect_box = QGroupBox("Reflections (one flat mirror or water surface)")
        self.add_reflection = QPushButton("Add Reflection")
        self.add_reflection.setCheckable(True)
        self.add_reflection.setToolTip("Click a point in the reflection, then the same point on the object.")
        self.add_reflection.toggled.connect(lambda on: self._mode_changed(self.add_reflection, on))
        self.reflect_tol = QSpinBox()
        self.reflect_tol.setRange(1, 100)
        self.reflect_tol.setValue(5)
        self.reflect_tol.setSuffix(" px")
        self.reflect_tol.setToolTip("How far off the object point may be (sets the wedge width).")
        self.reflect_tol.valueChanged.connect(self._tolerance_changed)
        self.reflect_list = QListWidget()
        self.reflect_list.itemClicked.connect(lambda _: setattr(self, "last_list", "reflection"))
        self.reflect_result = QLabel()
        self.reflect_result.setWordWrap(True)
        self.reflect_result.setTextFormat(Qt.RichText)
        row = QHBoxLayout()
        row.addWidget(self.add_reflection)
        row.addWidget(QLabel("Tolerance:"))
        row.addWidget(self.reflect_tol)
        rl = QVBoxLayout(reflect_box)
        rl.addLayout(row)
        rl.addWidget(self.reflect_list)
        rl.addWidget(self.reflect_result)

        # vanishing lines panel
        line_box = QGroupBox("Parallel lines (vanishing points)")
        self.add_line = QPushButton("Add Line")
        self.add_line.setCheckable(True)
        self.add_line.setToolTip("Click both ends of an edge that is parallel to the other edges of the set.")
        self.add_line.toggled.connect(lambda on: self._mode_changed(self.add_line, on))
        self.set_combo = QComboBox()
        self.set_combo.addItems(["Set 1", "Set 2", "Set 3"])
        self.set_combo.setToolTip("Edges parallel in the scene belong to the same set.")
        self.set_combo.currentIndexChanged.connect(self._refresh_lists)
        self.line_tol = QSpinBox()
        self.line_tol.setRange(1, 50)
        self.line_tol.setValue(2)
        self.line_tol.setSuffix(" px")
        self.line_tol.setToolTip("How far off each endpoint may be.")
        self.line_tol.valueChanged.connect(self._tolerance_changed)
        self.line_list = QListWidget()
        self.line_list.itemClicked.connect(lambda _: setattr(self, "last_list", "line"))
        self.line_result = QLabel()
        self.line_result.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.add_line)
        row.addWidget(self.set_combo)
        row.addWidget(QLabel("Tolerance:"))
        row.addWidget(self.line_tol)
        ll = QVBoxLayout(line_box)
        ll.addLayout(row)
        ll.addWidget(self.line_list)
        ll.addWidget(self.line_result)

        # camera intrinsics from the vanishing points
        camera_box = QGroupBox("Camera from vanishing points")
        self.camera_check = QCheckBox("Line sets follow perpendicular scene directions")
        self.camera_check.setToolTip(
            "For example the two walls of a building (sets 1 and 2) and its vertical edges (set 3). "
            "Gives the focal length and, with all three sets, the optical centre."
        )
        self.camera_check.toggled.connect(self.update_results)
        self.camera = None
        self.camera_result = QLabel()
        self.camera_result.setWordWrap(True)
        self.camera_result.setTextFormat(Qt.RichText)
        self.use_focal = QPushButton("Use as Focal")
        self.use_focal.setToolTip("Copy the estimated focal length into the sun test below.")
        self.use_focal.clicked.connect(self._use_focal)
        row = QHBoxLayout()
        row.addWidget(self.camera_check, 1)
        row.addWidget(self.use_focal)
        cl = QVBoxLayout(camera_box)
        cl.addLayout(row)
        cl.addWidget(self.camera_result)

        # sun versus metadata panel
        sun_box = QGroupBox("Sun versus metadata")
        self.capture = sun.read_capture(filename) if filename else sun.Capture()
        self.sun_info = QLabel()
        self.sun_info.setWordWrap(True)
        self.focal = QDoubleSpinBox()
        self.focal.setRange(50, 100000)
        self.focal.setDecimals(0)
        self.focal.setSuffix(" px")
        self.focal.setToolTip("Focal length in pixels; filled from EXIF FocalLengthIn35mmFilm when present.")
        if self.capture.focal_35mm:
            self.focal.setValue(sun.focal_from_35mm(self.capture.focal_35mm, self.width, self.height))
            self.focal_known = True
        else:
            self.focal.setValue(1.2 * max(self.width, self.height))  # about a 43 mm equivalent lens
            self.focal_known = False
        self.focal.valueChanged.connect(self._update_sun)
        self.vertical_combo = QComboBox()
        self.vertical_combo.addItems(["Assume level camera", "Set 1 is vertical", "Set 2 is vertical", "Set 3 is vertical"])
        self.vertical_combo.setToolTip(
            "Scene up direction: mark vertical edges (poles, walls) in a line set for a tilted camera."
        )
        self.vertical_combo.currentIndexChanged.connect(self._update_sun)
        self.heading = QDoubleSpinBox()
        self.heading.setRange(-1, 360)
        self.heading.setDecimals(0)
        self.heading.setSuffix("°")
        self.heading.setSpecialValueText("unknown")
        self.heading.setValue(self.capture.heading if self.capture.heading is not None else -1)
        self.heading.setToolTip("Compass direction the camera faced (EXIF GPSImgDirection); needed for the azimuth test.")
        self.heading.valueChanged.connect(self._update_sun)
        self.sun_result = QLabel()
        self.sun_result.setWordWrap(True)
        self.sun_result.setTextFormat(Qt.RichText)
        row = QHBoxLayout()
        row.addWidget(QLabel("Focal:"))
        row.addWidget(self.focal)
        row.addWidget(QLabel("Heading:"))
        row.addWidget(self.heading)
        sun_layout = QVBoxLayout(sun_box)
        sun_layout.addWidget(self.sun_info)
        sun_layout.addLayout(row)
        sun_layout.addWidget(self.vertical_combo)
        sun_layout.addWidget(self.sun_result)

        delete = QPushButton("Delete Selected")
        delete.clicked.connect(self._delete_selected)
        clear = QPushButton("Clear All")
        clear.clicked.connect(self._clear)
        save = QPushButton("Save...")
        save.clicked.connect(self._save)
        load = QPushButton("Load...")
        load.clicked.connect(self._load)
        buttons = QHBoxLayout()
        for b in (delete, clear, save, load):
            buttons.addWidget(b)

        help_label = QLabel(
            "Drag to pan, wheel to zoom. Only use real cast shadows on a flat or known "
            "surface and edges that are truly parallel in the scene."
        )
        help_label.setWordWrap(True)

        panel = QVBoxLayout()
        panel.addWidget(shadow_box, 1)
        panel.addWidget(reflect_box, 1)
        panel.addWidget(line_box, 1)
        panel.addWidget(camera_box)
        panel.addWidget(sun_box)
        panel.addLayout(buttons)
        panel.addWidget(help_label)
        side = QWidget()
        side.setLayout(panel)
        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(420)

        main = QHBoxLayout(self)
        main.addWidget(self.view, 1)
        main.addWidget(scroll)
        self.update_results()

    # interaction -------------------------------------------------------------

    def _mode_changed(self, button, on):
        if on:
            for other in (self.add_shadow, self.add_reflection, self.add_line):
                if other is not button and other.isChecked():
                    other.setChecked(False)
        self.pending = None
        self.redraw()

    def _on_click(self, x, y):
        if not (self.add_shadow.isChecked() or self.add_reflection.isChecked() or self.add_line.isChecked()):
            return
        if self.pending is None:
            self.pending = (x, y)
            self.redraw()
            return
        first, self.pending = self.pending, None
        if self.add_shadow.isChecked():
            self.shadows.append(geo.ShadowConstraint(first, (x, y), self.shadow_tol.value()))
        elif self.add_reflection.isChecked():
            self.reflections.append(geo.ShadowConstraint(first, (x, y), self.reflect_tol.value()))
        else:
            self.current_set().append(geo.Segment(first, (x, y), self.line_tol.value()))
        self.update_results()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.pending = None
            self.redraw()
        super().keyPressEvent(event)

    def current_set(self) -> list[geo.Segment]:
        return self.segments[self.set_combo.currentIndex()]

    def _tolerance_changed(self):
        for c in self.shadows:
            c.tolerance = self.shadow_tol.value()
        for c in self.reflections:
            c.tolerance = self.reflect_tol.value()
        for segs in self.segments.values():
            for s in segs:
                s.tolerance = self.line_tol.value()
        self.update_results()

    def _delete_selected(self):
        if self.last_list == "shadow":
            row = self.shadow_list.currentRow()
            if 0 <= row < len(self.shadows):
                del self.shadows[row]
        elif self.last_list == "reflection":
            row = self.reflect_list.currentRow()
            if 0 <= row < len(self.reflections):
                del self.reflections[row]
        elif self.last_list == "line":
            row = self.line_list.currentRow()
            if 0 <= row < len(self.current_set()):
                del self.current_set()[row]
        self.last_list = None
        self.update_results()

    def _clear(self):
        self.shadows.clear()
        self.reflections.clear()
        for segs in self.segments.values():
            segs.clear()
        self.pending = None
        self.update_results()

    def to_dict(self) -> dict:
        return {
            "image_size": [self.width, self.height],
            "shadows": [{"shadow": list(c.shadow), "object": list(c.obj), "tolerance": c.tolerance} for c in self.shadows],
            "lines": {
                str(k + 1): [{"a": list(s.a), "b": list(s.b), "tolerance": s.tolerance} for s in segs]
                for k, segs in self.segments.items()
            },
            "perpendicular_sets": self.camera_check.isChecked(),
            "reflections": [
                {"reflection": list(c.shadow), "object": list(c.obj), "tolerance": c.tolerance} for c in self.reflections
            ],
        }

    def from_dict(self, data: dict):
        self.shadows = [
            geo.ShadowConstraint(tuple(d["shadow"]), tuple(d["object"]), d.get("tolerance", 5)) for d in data.get("shadows", [])
        ]
        self.reflections = [
            geo.ShadowConstraint(tuple(d["reflection"]), tuple(d["object"]), d.get("tolerance", 5))
            for d in data.get("reflections", [])
        ]
        for k in self.segments:
            self.segments[k] = [
                geo.Segment(tuple(d["a"]), tuple(d["b"]), d.get("tolerance", 2))
                for d in data.get("lines", {}).get(str(k + 1), [])
            ]
        self.camera_check.blockSignals(True)
        self.camera_check.setChecked(bool(data.get("perpendicular_sets", False)))
        self.camera_check.blockSignals(False)
        self.update_results()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Annotations", "geometry.json", "JSON (*.json)")
        if path:
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Annotations", "", "JSON (*.json)")
        if path:
            with open(path) as f:
                self.from_dict(json.load(f))

    # analysis ------------------------------------------------------------------

    def update_results(self):
        self.shadow_check = geo.check_shadows(self.shadows, self.width, self.height) if self.shadows else None
        self.reflect_check = geo.check_reflections(self.reflections, self.width, self.height) if self.reflections else None
        self.line_checks = {k: geo.check_vanishing(s) for k, s in self.segments.items() if s}
        self._refresh_lists()
        self._write_summary()
        self._update_camera()
        self._update_sun()
        self.redraw()

    def _update_camera(self):
        self.camera = None
        sets = [cam.Direction(list(s), f"set {k + 1}") for k, s in self.segments.items() if len(s) >= 2]
        if not self.camera_check.isChecked():
            self.camera_result.setText("Tick when the sets are perpendicular in the scene to estimate the camera.")
        elif len(sets) < 2:
            self.camera_result.setText("Draw two or more lines in each of at least two sets.")
        else:
            self.camera = cam.estimate(sets, self.width, self.height, self.capture.focal_35mm)
            text = self.camera.summary()
            if self.camera.off_centre or self.camera.focal_verdict == "shorter":
                text = f"<b style='color:#d00'>Inconsistent camera</b>. {text}"
            if len(self.camera.pair_focals) > 1:
                text += "<br>Per pair, centre assumed: " + ", ".join(
                    f"{name} {f:.0f} px" if f is not None else f"{name} none" for name, f in self.camera.pair_focals
                ) + "."
            self.camera_result.setText(text)
        self.use_focal.setEnabled(self.camera is not None and self.camera.ok)

    def _use_focal(self):
        if self.camera is not None and self.camera.ok:
            self.focal.setValue(self.camera.focal)
            self.focal_known = True

    def _refresh_lists(self):
        bad_shadows = set(self.shadow_check.suspects) if self.shadow_check else set()
        if self.shadow_check and not self.shadow_check.consistent:
            bad_shadows |= {i for pair in self.shadow_check.conflicts for i in pair}
        self.shadow_list.clear()
        for i, c in enumerate(self.shadows):
            mark = "  <- suspect" if i in bad_shadows else ""
            self.shadow_list.addItem(f"#{i + 1}  shadow ({c.shadow[0]:.0f}, {c.shadow[1]:.0f})  wedge ±{np.degrees(c.half_angle):.1f}°{mark}")
        rc = self.reflect_check
        bad_reflections = set(rc.suspects) | {i for pair in rc.conflicts for i in pair} if rc and not rc.consistent else set()
        self.reflect_list.clear()
        for i, c in enumerate(self.reflections):
            mark = "  <- suspect" if i in bad_reflections else ""
            self.reflect_list.addItem(f"#{i + 1}  reflection ({c.shadow[0]:.0f}, {c.shadow[1]:.0f})  wedge ±{np.degrees(c.half_angle):.1f}°{mark}")
        k = self.set_combo.currentIndex()
        self.line_list.clear()
        res = self.line_checks.get(k)
        for i, s in enumerate(self.segments[k]):
            text = f"#{i + 1}  length {s.length:.0f} px"
            if res and res.enough:
                ang, dist = res.deviations[i]
                text += f"  off by {dist:.1f} px ({ang:.2f}°)"
                if i in res.flagged:
                    text += "  <- inconsistent"
            self.line_list.addItem(text)
        self.redraw()

    def _write_summary(self):
        c = self.shadow_check
        if c is None:
            self.shadow_result.setText("No shadows marked.")
        elif len(self.shadows) == 1:
            self.shadow_result.setText("1 shadow: add at least one more to test consistency.")
        elif c.consistent:
            where = []
            if len(c.front):
                where.append("in front of the camera (green)")
            if len(c.behind):
                where.append("behind the camera (blue)")
            self.shadow_result.setText(
                f"<b>Consistent</b>: one light source can explain all {len(self.shadows)} shadows, "
                f"with the light {' or '.join(where)}."
            )
        else:
            text = f"<b style='color:#d00'>Inconsistent</b>: no single light source explains all {len(self.shadows)} shadows."
            if c.suspects:
                text += " Removing any one of " + ", ".join(f"#{i + 1}" for i in c.suspects) + " restores consistency."
            if c.conflicts:
                text += " Pairs that contradict each other: " + ", ".join(f"#{i + 1}/#{j + 1}" for i, j in c.conflicts) + "."
            self.shadow_result.setText(text)
        self.shadow_result.setTextFormat(Qt.RichText)

        rc = self.reflect_check
        if rc is None:
            self.reflect_result.setText("No reflections marked.")
        elif len(self.reflections) == 1:
            self.reflect_result.setText("1 reflection: add at least one more to test consistency.")
        elif rc.consistent:
            self.reflect_result.setText(
                f"<b>Consistent</b>: one flat mirror can explain all {len(self.reflections)} reflections "
                "(their lines share the vanishing point of its normal)."
            )
        else:
            text = f"<b style='color:#d00'>Inconsistent</b>: no single flat mirror explains all {len(self.reflections)} reflections."
            if rc.suspects:
                text += " Removing any one of " + ", ".join(f"#{i + 1}" for i in rc.suspects) + " restores consistency."
            if rc.conflicts:
                text += " Pairs that contradict each other: " + ", ".join(f"#{i + 1}/#{j + 1}" for i, j in rc.conflicts) + "."
            text += " A curved or tilted second surface also breaks this test."
            self.reflect_result.setText(text)

        parts = []
        for k, res in self.line_checks.items():
            n = len(self.segments[k])
            if not res.enough:
                parts.append(f"Set {k + 1}: {n} line(s), need at least 3 (any two lines meet).")
            elif res.flagged:
                parts.append(
                    f"Set {k + 1}: <b style='color:#d00'>inconsistent</b>, line(s) "
                    + ", ".join(f"#{i + 1}" for i in res.flagged)
                    + " do not meet the others' vanishing point."
                )
            else:
                worst = max(d for _, d in res.deviations)
                parts.append(f"Set {k + 1}: <b>consistent</b>, {n} lines, worst endpoint {worst:.1f} px off.")
        self.line_result.setText("<br>".join(parts) if parts else "No lines marked.")
        self.line_result.setTextFormat(Qt.RichText)
        if self.shadow_check and len(self.shadows) > 1:
            state = "consistent" if self.shadow_check.consistent else "INCONSISTENT"
            self.info_message.emit(f"Shadows: {state} ({len(self.shadows)} constraints)")

    def measured_light(self) -> list[sun.LightRange]:
        c = self.shadow_check
        if not self.shadows or c is None or not c.consistent:
            return []
        K = sun.intrinsics(self.width, self.height, self.focal.value())
        vp = None
        k = self.vertical_combo.currentIndex() - 1
        if k >= 0:
            res = self.line_checks.get(k)
            if res is None or not res.enough or res.vanishing_point is None:
                return []
            vp = res.vanishing_point
        up = sun.up_direction(K, vp)
        out = []
        for poly, behind in ((c.front, False), (c.behind, True)):
            if len(poly) >= 3:
                out.append(sun.light_range(poly, behind, K, up))
        return out

    def _update_sun(self):
        cap = self.capture
        facts = []
        if cap.local_time:
            facts.append(f"taken {cap.local_time:%Y-%m-%d %H:%M:%S}")
        if cap.has_place:
            facts.append(f"at {cap.lat:.5f}, {cap.lon:.5f}")
        if cap.heading is not None:
            facts.append(f"facing {cap.heading:.0f}° ({'true' if cap.heading_ref != 'M' else 'magnetic'} north)")
        info = "EXIF: " + (", ".join(facts) if facts else "no capture time or position") + "."
        if not self.focal_known:
            info += " No focal length in EXIF: the value below is a guess; set it if you know the lens."
        if cap.heading_ref == "M":
            info += " The heading is magnetic: add the local declination for a true heading."
        self.sun_info.setText(info + "".join(f" {n}" for n in cap.notes))
        k = self.vertical_combo.currentIndex() - 1
        if k >= 0:
            res = self.line_checks.get(k)
            if res is None or not res.enough:
                self.sun_result.setText(f"Set {k + 1} needs at least 3 vertical edges.")
                return
        heading = self.heading.value() if self.heading.value() >= 0 else None
        result = sun.check(cap, self.measured_light(), heading)
        text = "<br>".join(result.lines)
        if result.consistent is True:
            text += "<br><b>Consistent</b>: the shadows agree with the sun at the stated time and place."
        elif result.consistent is False:
            text += (
                "<br><b style='color:#d00'>Inconsistent</b>: the shadows do not match the sun at the stated time "
                "and place. Check the focal length and vertical set before concluding the time, place or shadows are false."
            )
        if self.vertical_combo.currentIndex() == 0 and result.measured:
            text += "<br><i>Elevation assumes a level camera; mark vertical edges for a tilted one.</i>"
        self.sun_result.setText(text)

    # drawing -------------------------------------------------------------------

    def _add(self, item, z=1):
        item.setZValue(z)
        self.view.scene.addItem(item)
        self.overlay.append(item)

    def _point(self, x, y, color, filled=True, r=4.0):
        item = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
        item.setPos(x, y)
        item.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
        item.setPen(_pen(color, 1.5))
        if filled:
            item.setBrush(QBrush(color))
        self._add(item, 3)

    def _label(self, x, y, text, color):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(QBrush(color))
        item.setPos(x + 6, y + 6)
        item.setFlag(QGraphicsSimpleTextItem.ItemIgnoresTransformations)
        self._add(item, 4)

    def _line(self, a, b, color, width=2.0, dashed=False, z=2):
        item = QGraphicsLineItem(a[0], a[1], b[0], b[1])
        item.setPen(_pen(color, width, dashed))
        self._add(item, z)

    def _polygon(self, poly, fill):
        item = QGraphicsPolygonItem(QPolygonF([QPointF(float(x), float(y)) for x, y in poly]))
        item.setBrush(QBrush(fill))
        item.setPen(_pen(fill.lighter(), 1.0))
        self._add(item, 1)

    def redraw(self):
        for item in self.overlay:
            self.view.scene.removeItem(item)
        self.overlay = []
        diag = float(np.hypot(self.width, self.height))
        c = self.shadow_check
        bad = set()
        if c and not c.consistent:
            bad = set(c.suspects) | {i for pair in c.conflicts for i in pair}
        if c and c.consistent and self.show_region.isChecked() and len(self.shadows) > 1:
            if len(c.front):
                self._polygon(c.front, FRONT_FILL)
            if len(c.behind):
                self._polygon(c.behind, BEHIND_FILL)
        for i, s in enumerate(self.shadows):
            color = BAD_COLOR if i in bad else SHADOW_COLOR
            behind = bool(c and c.consistent and not len(c.front) and len(c.behind))
            for ray in s.boundary_rays(behind):
                end = np.asarray(s.shadow) + ray * 3 * diag
                self._line(s.shadow, end, color, 1.0, dashed=True)
            self._line(s.shadow, s.obj, color, 2.5)
            self._point(*s.shadow, color, True)
            self._point(*s.obj, color, False)
            self._label(*s.shadow, f"#{i + 1}", color)
        rc = self.reflect_check
        bad_r = set(rc.suspects) | {i for pair in rc.conflicts for i in pair} if rc and not rc.consistent else set()
        if rc and rc.consistent and self.show_region.isChecked() and len(self.reflections) > 1:
            if len(rc.front):
                self._polygon(rc.front, REFLECT_FILL)
            if len(rc.behind):
                self._polygon(rc.behind, REFLECT_FILL)
        for i, s in enumerate(self.reflections):
            color = BAD_COLOR if i in bad_r else REFLECT_COLOR
            behind = bool(rc and rc.consistent and not len(rc.front) and len(rc.behind))
            for ray in s.boundary_rays(behind):
                self._line(s.shadow, np.asarray(s.shadow) + ray * 3 * diag, color, 1.0, dashed=True)
            self._line(s.shadow, s.obj, color, 2.5)
            self._point(*s.shadow, color, False)
            self._point(*s.obj, color, True)
            self._label(*s.obj, f"R{i + 1}", color)
        for k, segs in self.segments.items():
            res = self.line_checks.get(k)
            base = SET_COLORS[k]
            vp = None
            if res is not None and res.vanishing_point is not None and abs(res.vanishing_point[2]) > 1e-9:
                vp = res.vanishing_point[:2] / res.vanishing_point[2]
                if np.hypot(*(vp - [self.width / 2, self.height / 2])) > 20 * diag:
                    vp = None
            for i, s in enumerate(segs):
                color = BAD_COLOR if res and i in res.flagged else base
                if vp is not None:
                    self._line(s.b if np.hypot(*(np.asarray(s.b) - vp)) < np.hypot(*(np.asarray(s.a) - vp)) else s.a,
                               vp, base, 1.0, dashed=True, z=1)
                self._line(s.a, s.b, color, 2.5)
                self._point(*s.a, color, True, 3)
                self._point(*s.b, color, True, 3)
                self._label(*s.b, f"{k + 1}.{i + 1}", color)
            if vp is not None:
                self._point(float(vp[0]), float(vp[1]), base, False, 7)
        cam_est = self.camera
        if cam_est is not None and cam_est.ok and cam_est.free_centre and cam_est.principal is not None:
            centre, p = cam_est.centre, cam_est.principal
            r = 6
            self._line((centre[0] - r, centre[1]), (centre[0] + r, centre[1]), CAMERA_COLOR, 1.5, z=3)
            self._line((centre[0], centre[1] - r), (centre[0], centre[1] + r), CAMERA_COLOR, 1.5, z=3)
            self._line(centre, p, CAMERA_COLOR, 1.0, dashed=True, z=3)
            color = BAD_COLOR if cam_est.off_centre else CAMERA_COLOR
            self._point(float(p[0]), float(p[1]), color, True, 5)
            self._label(float(p[0]), float(p[1]), "optical centre", color)
            if cam_est.principal_cov is not None:
                vals, vecs = np.linalg.eigh(cam_est.principal_cov)
                t = np.linspace(0, 2 * np.pi, 49)
                ring = p + (vecs @ (np.sqrt(np.maximum(vals, 0))[:, None] * 2.45 * np.stack([np.cos(t), np.sin(t)]))).T
                for a, b in zip(ring[:-1], ring[1:]):
                    self._line(a, b, color, 1.5, z=3)
        if self.pending is not None:
            color = (
                SHADOW_COLOR
                if self.add_shadow.isChecked()
                else REFLECT_COLOR
                if self.add_reflection.isChecked()
                else SET_COLORS[self.set_combo.currentIndex()]
            )
            self._point(*self.pending, color, True, 5)
