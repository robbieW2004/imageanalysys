import cv2 as cv
import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView,
    QTableWidgetItem,
    QTableWidget,
    QVBoxLayout,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QCheckBox,
)

from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.core.utility import by_rows, norm_mat, modify_font, norm_img, equalize_img
from gui.sherloq_app.ui.viewer import ImageViewer


class PcaWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super(PcaWidget, self).__init__(parent)

        self.component_combo = QComboBox()
        self.component_combo.addItems([self.tr(f"#{i + 1}") for i in range(3)])
        self.distance_radio = QRadioButton(self.tr("Distance"))
        self.distance_radio.setToolTip(
            self.tr("Distance from the closest point on selected component")
        )
        self.project_radio = QRadioButton(self.tr("Projection"))
        self.project_radio.setToolTip(
            self.tr("Projection onto the selected principal component")
        )
        self.crossprod_radio = QRadioButton(self.tr("Cross product"))
        self.crossprod_radio.setToolTip(
            self.tr("Cross product between input and selected component")
        )
        self.distance_radio.setChecked(True)
        self.last_radio = self.distance_radio
        self.invert_check = QCheckBox(self.tr("Invert"))
        self.invert_check.setToolTip(self.tr("Output bitwise complement"))
        self.equalize_check = QCheckBox(self.tr("Equalize"))
        self.equalize_check.setToolTip(self.tr("Apply histogram equalization"))

        rows, cols, chans = image.shape
        # same mean, components and variances as cv.PCACompute2, without a
        # float64 copy of every pixel (gigabytes for a 48 MP photo)
        cov, mu = cv.calcCovarMatrix(
            np.reshape(image, (rows * cols, chans)), None, cv.COVAR_NORMAL | cv.COVAR_ROWS | cv.COVAR_SCALE, cv.CV_64F
        )
        _, ew, ev = cv.eigen(cov)
        # every view is linear in the centred pixel x - mu: one cv.transform
        # with an affine 3x4 matrix each, from a single float32 copy
        self.pixels = image.astype(np.float32)
        self.mu = mu.ravel()
        self.ev = ev
        self.p = self._affine(ev)  # projection on the components
        self.output = {}  # views are computed when first shown

        table_data = [
            [mu[0, 2], mu[0, 1], mu[0, 0]],
            [ev[0, 2], ev[0, 1], ev[0, 0]],
            [ev[1, 2], ev[1, 1], ev[1, 0]],
            [ev[2, 2], ev[2, 1], ev[2, 0]],
            [ew[2, 0], ew[1, 0], ew[0, 0]],
        ]
        table_widget = QTableWidget(5, 4)
        table_widget.setHorizontalHeaderLabels(
            [self.tr("Element"), self.tr("Red"), self.tr("Green"), self.tr("Blue")]
        )
        table_widget.setItem(0, 0, QTableWidgetItem(self.tr("Mean vector")))
        table_widget.setItem(1, 0, QTableWidgetItem(self.tr("Eigenvector 1")))
        table_widget.setItem(2, 0, QTableWidgetItem(self.tr("Eigenvector 2")))
        table_widget.setItem(3, 0, QTableWidgetItem(self.tr("Eigenvector 3")))
        table_widget.setItem(4, 0, QTableWidgetItem(self.tr("Eigenvalues")))
        for i in range(len(table_data)):
            modify_font(table_widget.item(i, 0), bold=True)
            for j in range(len(table_data[i])):
                table_widget.setItem(i, j + 1, QTableWidgetItem(str(table_data[i][j])))
        table_widget.resizeColumnsToContents()
        table_widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        table_widget.setMaximumHeight(190)

        self.viewer = ImageViewer(image, image, None)
        self.process()

        self.component_combo.currentIndexChanged.connect(self.process)
        self.distance_radio.clicked.connect(self.process)
        self.project_radio.clicked.connect(self.process)
        self.crossprod_radio.clicked.connect(self.process)
        self.invert_check.stateChanged.connect(self.process)
        self.equalize_check.stateChanged.connect(self.process)

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel(self.tr("Component:")))
        top_layout.addWidget(self.component_combo)
        top_layout.addWidget(QLabel(self.tr("Mode:")))
        top_layout.addWidget(self.distance_radio)
        top_layout.addWidget(self.project_radio)
        top_layout.addWidget(self.crossprod_radio)
        top_layout.addWidget(self.invert_check)
        top_layout.addWidget(self.equalize_check)
        top_layout.addStretch()
        bottom_layout = QHBoxLayout()
        bottom_layout.addWidget(table_widget)

        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.viewer)
        main_layout.addLayout(bottom_layout)
        self.setLayout(main_layout)

    def _affine(self, m):
        """``m @ (x - mu)`` for every pixel, as float32."""
        m = np.asarray(m, np.float64)
        affine = np.hstack([m, -(m @ self.mu)[:, None]]).astype(np.float32)
        return by_rows(lambda part: cv.transform(part, affine), self.pixels)

    def view(self, component, kind):
        """0 = distance from the component axis, 1 = projection on it, 2 = cross product."""
        key = (component, kind)
        if key not in self.output:
            v = self.ev[component]
            if kind == 1:
                self.output[key] = norm_mat(self.p[:, :, component], to_bgr=True)
            else:
                # x cross v = K x, with K the cross product matrix of -v
                k = np.array([[0, v[2], -v[1]], [-v[2], 0, v[0]], [v[1], -v[0], 0]])
                cross = self._affine(k)
                if kind == 2:
                    self.output[key] = norm_img(cross)
                else:
                    ones = np.ones((1, 3), np.float32)
                    length = by_rows(lambda part: cv.sqrt(cv.transform(cv.multiply(part, part), ones)), cross)
                    distance = length.reshape(cross.shape[:2]) / float(np.linalg.norm(v))
                    self.output[key] = norm_mat(distance, to_bgr=True)
        return self.output[key]

    def process(self):
        index = self.component_combo.currentIndex()
        if self.distance_radio.isChecked():
            output = self.view(index, 0)
            self.last_radio = self.distance_radio
        elif self.project_radio.isChecked():
            output = self.view(index, 1)
            self.last_radio = self.project_radio
        elif self.crossprod_radio.isChecked():
            output = self.view(index, 2)
            self.last_radio = self.crossprod_radio
        else:
            self.last_radio.setChecked(True)
            return
        if self.invert_check.isChecked():
            output = cv.bitwise_not(output)
        if self.equalize_check.isChecked():
            output = equalize_img(output)
        self.viewer.update_processed(output)
