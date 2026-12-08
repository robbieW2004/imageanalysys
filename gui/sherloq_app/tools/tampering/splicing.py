import os
from time import time

import cv2 as cv
import numpy as np
from PySide6.QtCore import QCoreApplication, QThread, Signal
from PySide6.QtWidgets import QPushButton, QGridLayout, QMessageBox

from gui.sherloq_app.core.jpeg import estimate_qf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.core.utility import modify_font, norm_mat
from gui.sherloq_app.ui.viewer import ImageViewer


class NoiseWorker(QThread):
    """Noiseprint extraction: minutes on a CPU for a large photo, so it runs
    off the interface thread."""

    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, gray, filename):
        super().__init__()
        self.image, self.gray, self.filename = image, gray, filename

    def run(self):
        try:
            qf = estimate_qf(self.image, self.filename)
            from gui.noiseprint.noiseprint import genNoiseprint  # PyTorch loads only when needed

            self.result_ready.emit(genNoiseprint(self.gray, qf, model_name="net"))
        except Exception as e:  # missing PyTorch, out of memory, ...
            self.error.emit(f"{type(e).__name__}: {e}")


class SplicingWidget(ToolWidget):
    def __init__(self, image, filename=None, parent=None):
        super(SplicingWidget, self).__init__(parent)

        self.image = image
        self.filename = filename  # lets Noiseprint read the file's real JPEG tables
        self.image0 = (
            cv.cvtColor(self.image, cv.COLOR_BGR2GRAY).astype(np.float32) / 255
        )
        self.noise = self.map = None
        self.worker = None

        self.noise_button = QPushButton(self.tr("(1/2) Estimate noise"))
        modify_font(self.noise_button, bold=True)
        gray = np.full_like(self.image, 127)
        self.noise_viewer = ImageViewer(
            self.image, gray, self.tr("Estimated noise print"), export=True
        )
        self.map_button = QPushButton(self.tr("(2/2) Compute heatmap"))
        modify_font(self.map_button, bold=True)
        self.map_button.setEnabled(False)
        self.map_viewer = ImageViewer(
            self.image, gray, self.tr("Splicing probability heatmap")
        )

        self.noise_button.clicked.connect(self.estimate_noise)
        self.noise_button.toggled.connect(self.estimate_noise)
        self.map_button.clicked.connect(self.compute_map)
        self.map_button.toggled.connect(self.compute_map)

        main_layout = QGridLayout()
        main_layout.addWidget(self.noise_viewer, 0, 0)
        main_layout.addWidget(self.noise_button, 1, 0)
        main_layout.addWidget(self.map_viewer, 0, 1)
        main_layout.addWidget(self.map_button, 1, 1)
        self.setLayout(main_layout)

    def estimate_noise(self):
        if self.noise is None:
            if self.worker is not None:  # already running
                return
            self.start = time()
            self.noise_button.setText(self.tr("Estimating noise, please wait..."))
            self.noise_button.setEnabled(False)
            modify_font(self.noise_button, bold=False, italic=True)
            self.worker = NoiseWorker(self.image, self.image0, self.filename)
            self.worker.result_ready.connect(self.noise_ready)
            self.worker.error.connect(self.noise_failed)
            keep_alive(self.worker)
            self.worker.start()
            return
        self.noise_button.setChecked(True)

    def noise_failed(self, message):
        self.worker = None
        self.noise_button.setEnabled(True)
        self.noise_button.setText(self.tr("(1/2) Estimate noise"))
        modify_font(self.noise_button, bold=True, italic=False)
        QMessageBox.critical(self, self.tr("Error"), message)

    def noise_ready(self, noise):
        self.worker = None
        self.noise = noise
        # range without the 34 px border the network leaves unreliable; small
        # images have no interior (and OpenCV 5 aborts on an empty array)
        inner = self.noise[34:-34, 34:-34]
        if inner.size == 0:
            inner = self.noise
        vmin, vmax = float(np.min(inner)), float(np.max(inner))
        self.noise_viewer.update_processed(norm_mat(self.noise.clip(vmin, vmax), to_bgr=True))
        elapsed = time() - self.start
        self.noise_button.setEnabled(True)
        self.noise_button.setText(self.tr(f"Noise estimated ({elapsed:.1f} s)"))
        modify_font(self.noise_button, bold=False, italic=False)
        self.map_button.setEnabled(True)
        self.noise_button.setCheckable(True)
        self.noise_button.setChecked(True)

    def compute_map(self):
        from gui.noiseprint.noiseprint_blind import genMappUint8, noiseprint_blind_post

        if self.map is None:
            start = time()
            self.map_button.setText(self.tr("Computing heatmap, please wait..."))
            modify_font(self.map_button, bold=False, italic=True)
            QCoreApplication.processEvents()

            mapp, valid, range0, range1, imgsize, other = noiseprint_blind_post(
                self.noise, self.image0
            )
            if mapp is None:
                QMessageBox.critical(
                    self, self.tr("Error"), self.tr("Too many invalid blocks!")
                )
                return
            self.map = cv.applyColorMap(
                genMappUint8(mapp, valid, range0, range1, imgsize), cv.COLORMAP_JET
            )
            self.map_viewer.update_processed(self.map)
            elapsed = time() - start

            self.map_button.setText(self.tr(f"Heatmap computed ({elapsed:.1f} s)"))
            modify_font(self.map_button, bold=False, italic=False)
            self.map_button.setCheckable(True)
        self.map_button.setChecked(True)
        self.noise_viewer.viewChanged.connect(self.map_viewer.changeView)
        self.map_viewer.viewChanged.connect(self.noise_viewer.changeView)
