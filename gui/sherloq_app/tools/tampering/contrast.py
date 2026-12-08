import cv2 as cv
import numpy as np
from PySide6.QtWidgets import (
    QPushButton,
    QComboBox,
    QLabel,
    QHBoxLayout,
    QVBoxLayout,
)

from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.core.utility import gray_to_bgr, pad_image
from gui.sherloq_app.ui.viewer import ImageViewer


def _minmax(a):
    """Rows scaled to 0..1 like cv.normalize(NORM_MINMAX); constant rows become 0."""
    lo, hi = a.min(axis=1, keepdims=True), a.max(axis=1, keepdims=True)
    span = hi - lo
    return np.where(span > 0, (a - lo) / np.where(span > 0, span, 1), 0)


def block_scores(gray, avg, tri, block, max_err=0.185, max_sim=0.75):
    """Histogram gap error, channel similarity and their product for every
    ``block`` x ``block`` area (Stamm and Liu's contrast enhancement cues),
    all blocks at once. Grids have one spare row and column, left at 0."""
    rows, cols = gray.shape
    by, bx = rows // block, cols // block
    error = np.zeros((by + 1, bx + 1), np.float32)
    chsim = np.zeros_like(error)
    joint = np.zeros_like(error)
    if not by or not bx:
        return error, chsim, joint
    g = gray[: by * block, : bx * block]
    ids = (np.arange(by)[:, None] * bx + np.arange(bx)[None, :]).repeat(block, 0).repeat(block, 1)
    hist = np.bincount((ids * 256 + g).ravel(), minlength=by * bx * 256).reshape(by * bx, 256).astype(np.float64)

    window = np.arange(256).astype(np.float32)
    cutoff = 8
    window[:cutoff] = (1 - np.cos(np.pi * window[:cutoff] / cutoff)) / 2
    window[-cutoff:] = (1 + np.cos(np.pi * (window[-cutoff:] + cutoff - 255) / cutoff)) / 2
    window[cutoff:-cutoff] = 1
    weight = ((np.arange(256) - 128) / 128) ** 2

    hist = _minmax(hist * window)
    mag = _minmax(np.abs(np.fft.fftshift(np.fft.fft(hist, axis=1), axes=1)))
    k = np.arange(2, 254)
    yl = 2 * hist[:, k - 1] - hist[:, k - 2]
    yr = 2 * hist[:, k + 1] - hist[:, k + 2]
    diff = np.maximum(np.abs(hist[:, k] - (yl + yr) / 2).max(axis=1), 0)
    ed = mag.sum(axis=1)
    en = (mag * weight).sum(axis=1)
    err = np.where(ed > 0, en / np.where(ed > 0, ed, 1), 0)
    err = np.where(err > max_err, 1, err / max_err) * np.sqrt(diff)
    err = np.where(ed > 0, err, 0)

    def block_mean(a):
        return a[: by * block, : bx * block].reshape(by, block, bx, block).mean(axis=(1, 3), dtype=np.float64).ravel()

    avg_m, tri_m = block_mean(avg), block_mean(tri)
    sim = np.where(avg_m > 0, tri_m / np.where(avg_m > 0, avg_m, 1), 0)
    sim = np.where(avg_m > 0, np.where(sim > max_sim, 1, sim / max_sim), 0)
    error[:by, :bx] = err.reshape(by, bx)
    chsim[:by, :bx] = sim.reshape(by, bx)
    joint[:by, :bx] = (err * sim).reshape(by, bx)
    return error, chsim, joint


class ContrastWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super(ContrastWidget, self).__init__(parent)

        self.algo_combo = QComboBox()
        self.algo_combo.addItems(
            [
                self.tr("Histogram Error"),
                self.tr("Channel Similarity"),
                self.tr("Joint probability"),
            ]
        )
        self.algo_combo.setToolTip(
            self.tr("Joint Probability merges Histogram Error and Channel Similarity")
        )
        self.algo_combo.setCurrentIndex(2)
        self.block_combo = QComboBox()
        self.block_combo.addItems(["32", "64", "128", "256"])
        self.block_combo.setCurrentIndex(1)
        self.block_combo.setToolTip(self.tr("Size of analyzed blocks"))
        self.process_button = QPushButton(self.tr("Process"))
        self.process_button.setToolTip(self.tr("Perform contrast enhancement analysis"))

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel(self.tr("Algorithm:")))
        top_layout.addWidget(self.algo_combo)
        top_layout.addWidget(QLabel(self.tr("Block size:")))
        top_layout.addWidget(self.block_combo)
        top_layout.addWidget(self.process_button)
        top_layout.addStretch()

        self.image = image
        self.viewer = ImageViewer(self.image, self.image)
        self.error = self.chsim = self.joint = None
        self.canceled = False

        self.process_button.clicked.connect(self.process)
        self.algo_combo.currentIndexChanged.connect(self.choose)
        self.block_combo.currentIndexChanged.connect(self.reset)

        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.viewer)
        self.setLayout(main_layout)

    def reset(self):
        self.viewer.update_processed(self.image)
        self.process_button.setEnabled(True)
        self.error = self.chsim = self.joint = None

    def cancel(self):
        self.canceled = True

    def choose(self):
        if any([i is None for i in [self.error, self.chsim, self.joint]]):
            return
        algo = self.algo_combo.currentIndex()
        if algo == 0:
            output = self.error
        elif algo == 1:
            output = self.chsim
        elif algo == 2:
            output = self.joint
        else:
            return
        self.viewer.update_processed(output)

    def process(self):
        rows0, cols0, _ = self.image.shape
        block = int(self.block_combo.currentText())
        color = pad_image(self.image, block)
        gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
        rows, cols = gray.shape

        kx, ky = cv.getDerivKernels(1, 1, 1)
        bd, gd, rd = [cv.sepFilter2D(c, cv.CV_32F, kx, ky) for c in cv.split(color)]
        tri = (np.abs(gd - rd) + np.abs(gd - bd) + np.abs(rd - bd)) / 3
        avg = (np.abs(bd) + np.abs(gd) + np.abs(rd)) / 3

        self.error, self.chsim, self.joint = block_scores(gray, avg, tri, block)
        self.chsim = cv.medianBlur(cv.convertScaleAbs(self.chsim, None, 255), 3)
        self.chsim = gray_to_bgr(
            cv.resize(self.chsim, None, None, block, block, cv.INTER_NEAREST)[
                :rows0, :cols0
            ]
        )
        self.error = cv.medianBlur(cv.convertScaleAbs(self.error, None, 255), 3)
        self.error = gray_to_bgr(
            cv.resize(self.error, None, None, block, block, cv.INTER_NEAREST)[
                :rows0, :cols0
            ]
        )
        self.joint = cv.medianBlur(cv.convertScaleAbs(self.joint, None, 255), 3)
        self.joint = gray_to_bgr(
            cv.resize(self.joint, None, None, block, block, cv.INTER_NEAREST)[
                :rows0, :cols0
            ]
        )
        self.process_button.setEnabled(False)
        self.choose()
