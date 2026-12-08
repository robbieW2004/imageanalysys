from time import time

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QSpinBox,
    QPushButton,
    QProgressDialog,
    QLabel,
)

from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.core.utility import elapsed_time, norm_mat
from gui.sherloq_app.ui.viewer import ImageViewer
from gui.sherloq_app.core import forensics


class MinMaxWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super(MinMaxWidget, self).__init__(parent)

        self.chan_combo = QComboBox()
        self.chan_combo.addItems(
            [
                self.tr("Luminance"),
                self.tr("Red"),
                self.tr("Green"),
                self.tr("Blue"),
                self.tr("RGB Norm"),
            ]
        )
        colors = [
            self.tr("Red"),
            self.tr("Green"),
            self.tr("Blue"),
            self.tr("White"),
            self.tr("Black"),
        ]
        self.process_button = QPushButton(self.tr("Process"))

        self.min_combo = QComboBox()
        self.min_combo.addItems(colors)
        self.min_combo.setCurrentIndex(1)

        self.max_combo = QComboBox()
        self.max_combo.addItems(colors)
        self.max_combo.setCurrentIndex(0)

        self.filter_spin = QSpinBox()
        self.filter_spin.setRange(0, 5)
        self.filter_spin.setSpecialValueText(self.tr("Off"))

        self.image = image
        self.viewer = ImageViewer(self.image, self.image)
        self.low = self.high = None
        self.stopped = False
        self.change()

        self.process_button.clicked.connect(self.preprocess)
        self.chan_combo.currentIndexChanged.connect(self.change)
        self.min_combo.currentIndexChanged.connect(self.process)
        self.max_combo.currentIndexChanged.connect(self.process)
        self.filter_spin.valueChanged.connect(self.process)

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel(self.tr("Channel:")))
        top_layout.addWidget(self.chan_combo)
        top_layout.addWidget(self.process_button)
        top_layout.addWidget(QLabel(self.tr("Minimum:")))
        top_layout.addWidget(self.min_combo)
        top_layout.addWidget(QLabel(self.tr("Maximum:")))
        top_layout.addWidget(self.max_combo)
        top_layout.addWidget(QLabel(self.tr("Filter:")))
        top_layout.addWidget(self.filter_spin)
        top_layout.addStretch()
        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.viewer)
        self.setLayout(main_layout)

    @staticmethod
    def blk_filter(img, radius):
        """Standard deviation of each (2 * radius + 1)^2 block, painted over the block."""
        rows, cols = img.shape
        block = 2 * radius + 1
        ny, nx = len(range(radius, rows, block)), len(range(radius, cols, block))
        result = np.zeros((rows, cols), np.float32)
        if ny and nx:
            h, w = min(ny * block, rows), min(nx * block, cols)
            f = np.zeros((ny * block, nx * block), np.float32)
            n = np.zeros_like(f)
            f[:h, :w] = img[:h, :w]
            n[:h, :w] = 1

            def sums(a):
                return a.reshape(ny, block, nx, block).sum(axis=(1, 3), dtype=np.float64)

            count = sums(n)
            mean = sums(f) / count
            std = np.sqrt(np.maximum(sums(f * f) / count - mean * mean, 0))
            big = cv.resize(std.astype(np.float32), (nx * block, ny * block), interpolation=cv.INTER_NEAREST)
            result[:h, :w] = big[:h, :w]
        return cv.normalize(result, None, 0, 127, cv.NORM_MINMAX, cv.CV_8UC1)

    def change(self):
        self.min_combo.setEnabled(False)
        self.max_combo.setEnabled(False)
        self.filter_spin.setEnabled(False)
        self.process_button.setEnabled(True)
        self.viewer.update_processed(self.image)

    def preprocess(self):
        start = time()
        channel = self.chan_combo.currentIndex()
        if channel == 0:
            img = cv.cvtColor(self.image, cv.COLOR_BGR2GRAY)
        elif channel == 4:
            b, g, r = cv.split(self.image.astype(np.float64))
            img = cv.sqrt(cv.pow(b, 2) + cv.pow(g, 2) + cv.pow(r, 2))
        else:
            img = self.image[:, :, 3 - channel]
        self.low, self.high = forensics.minmax_extrema(img)
        self.min_combo.setEnabled(True)
        self.max_combo.setEnabled(True)
        self.filter_spin.setEnabled(True)
        self.process_button.setEnabled(False)
        self.process()
        self.info_message.emit(self.tr(f"Min/Max Deviation = {elapsed_time(start)}"))

    def cancel(self):
        self.stopped = True

    def process(self):
        minmax = np.zeros_like(self.image)
        minimum = self.min_combo.currentIndex()
        maximum = self.max_combo.currentIndex()
        radius = self.filter_spin.value()
        if radius > 0:
            start = time()
            radius += 3
            if minimum < 4:
                low = self.blk_filter(self.low, radius)
                if minimum <= 2:
                    minmax[:, :, 2 - minimum] = low
                else:
                    minmax = np.repeat(low[:, :, np.newaxis], 3, axis=2)
            if maximum < 4:
                high = self.blk_filter(self.high, radius)
                if maximum <= 2:
                    minmax[:, :, 2 - maximum] += high
                else:
                    minmax += np.repeat(high[:, :, np.newaxis], 3, axis=2)
            minmax = norm_mat(minmax)
            self.info_message.emit(self.tr(f"Min/Max Filter = {elapsed_time(start)}"))
        else:
            if minimum == 0:
                minmax[self.low] = [0, 0, 255]
            elif minimum == 1:
                minmax[self.low] = [0, 255, 0]
            elif minimum == 2:
                minmax[self.low] = [255, 0, 0]
            elif minimum == 3:
                minmax[self.low] = [255, 255, 255]
            if maximum == 0:
                minmax[self.high] = [0, 0, 255]
            elif maximum == 1:
                minmax[self.high] = [0, 255, 0]
            elif maximum == 2:
                minmax[self.high] = [255, 0, 0]
            elif maximum == 3:
                minmax[self.high] = [255, 255, 255]
        self.viewer.update_processed(minmax)
