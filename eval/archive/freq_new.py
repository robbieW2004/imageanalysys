from time import time

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QGridLayout, QSpinBox

from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.core.utility import norm_mat, elapsed_time, modify_font
from gui.sherloq_app.ui.viewer import ImageViewer


def smooth_disc(rows, cols, split, smooth):
    """Low pass mask: a disc of ``split`` % of the half diagonal, blurred by a
    Gaussian kernel of ``smooth`` % of it. A large blur runs on a reduced
    grid (the result is smooth, so upscaling loses nothing visible) instead of
    a kernel over a thousand taps wide at full size."""
    half = np.sqrt(rows**2 + cols**2) / 2
    radius = int(half * split / 100)
    kernel = 2 * int(half * smooth / 100) + 1
    step = max(1, kernel // 64)
    if step == 1:
        mask = cv.circle(np.zeros((rows, cols), np.float32), (cols // 2, rows // 2), radius, 1, cv.FILLED)
        mask = cv.GaussianBlur(mask, (kernel, kernel), 0)
    else:
        sigma = 0.3 * ((kernel - 1) * 0.5 - 1) + 0.8  # what OpenCV derives from the kernel size
        r, c = -(-rows // step), -(-cols // step)
        small = np.zeros((r, c), np.float32)
        yy, xx = np.ogrid[:r, :c]
        # disc at sub-pixel accuracy: the share of each coarse cell inside the circle
        sub = 4
        for oy in range(sub):
            for ox in range(sub):
                y = (yy + (oy + 0.5) / sub) * step - 0.5 - rows // 2
                x = (xx + (ox + 0.5) / sub) * step - 0.5 - cols // 2
                small += (y * y + x * x <= radius * radius).astype(np.float32)
        small /= sub * sub
        if not small.any():  # disc smaller than a sample: a point, as cv.circle draws
            small[(rows // 2) // step, (cols // 2) // step] = 1
        k = 2 * int(3 * sigma / step) + 1
        small = cv.GaussianBlur(small, (k, k), sigma / step)
        # sample the coarse grid at the centre of every full resolution pixel
        mx = ((np.arange(cols, dtype=np.float32) + 0.5) / step - 0.5)[None, :].repeat(rows, 0)
        my = ((np.arange(rows, dtype=np.float32) + 0.5) / step - 0.5)[:, None].repeat(cols, 1)
        mask = cv.remap(small, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    top = float(mask.max())
    return mask / top if top > 0 else mask


class FrequencyWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super(FrequencyWidget, self).__init__(parent)

        self.split_spin = QSpinBox()
        self.split_spin.setRange(0, 100)
        self.split_spin.setValue(15)
        self.split_spin.setSuffix(self.tr(" %"))

        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(0, 100)
        self.smooth_spin.setValue(25)
        self.smooth_spin.setSuffix(self.tr(" %"))
        self.smooth_spin.setSpecialValueText(self.tr("Off"))

        self.thr_spin = QSpinBox()
        self.thr_spin.setRange(0, 100)
        self.thr_spin.setValue(0)
        self.thr_spin.setSuffix(self.tr(" %"))
        self.thr_spin.setSpecialValueText(self.tr("Off"))

        self.zero_label = QLabel()
        modify_font(self.zero_label, italic=True)

        self.filter_spin = QSpinBox()
        self.filter_spin.setRange(0, 15)
        self.filter_spin.setValue(0)
        self.filter_spin.setSuffix(self.tr(" px"))
        self.filter_spin.setSpecialValueText(self.tr("Off"))

        self.split_spin.valueChanged.connect(self.process)
        self.smooth_spin.valueChanged.connect(self.process)
        self.thr_spin.valueChanged.connect(self.process)
        self.filter_spin.valueChanged.connect(self.postprocess)

        self.image = image
        gray = cv.cvtColor(self.image, cv.COLOR_BGR2GRAY)
        rows, cols = gray.shape
        height = cv.getOptimalDFTSize(rows)
        width = cv.getOptimalDFTSize(cols)
        padded = cv.copyMakeBorder(
            gray, 0, height - rows, 0, width - cols, cv.BORDER_CONSTANT
        )
        # the spectrum stays unshifted (the mask is shifted instead: one float
        # plane, not two); only the displayed magnitude and phase are centred
        self.padded = padded.astype(np.float32)
        self.spectrum = cv.dft(self.padded, flags=cv.DFT_COMPLEX_OUTPUT)
        # NumPy plane copies: cv.split is three times slower on large arrays
        magnitude, phase = cv.cartToPolar(*(np.ascontiguousarray(self.spectrum[:, :, i]) for i in (0, 1)))
        self.magnitude0 = cv.normalize(
            cv.log(np.fft.fftshift(magnitude)), None, 0, 255, cv.NORM_MINMAX
        )
        self.phase0 = np.fft.fftshift(phase)
        del magnitude, phase
        self.phase0 = cv.normalize(self.phase0, None, 0, 255, cv.NORM_MINMAX)
        self.magnitude = self.phase = None

        self.low_viewer = ImageViewer(
            self.image, self.image, self.tr("Low frequency"), export=True
        )
        self.high_viewer = ImageViewer(
            self.image, self.image, self.tr("High frequency"), export=True
        )
        self.mag_viewer = ImageViewer(
            self.image, None, self.tr("DFT Magnitude"), export=True
        )
        self.phase_viewer = ImageViewer(
            self.image, None, self.tr("DFT Phase"), export=True
        )
        self.process()

        self.low_viewer.viewChanged.connect(self.high_viewer.changeView)
        self.high_viewer.viewChanged.connect(self.low_viewer.changeView)
        self.mag_viewer.viewChanged.connect(self.phase_viewer.changeView)
        self.phase_viewer.viewChanged.connect(self.mag_viewer.changeView)

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel(self.tr("Separation:")))
        top_layout.addWidget(self.split_spin)
        top_layout.addWidget(QLabel(self.tr("Smooth:")))
        top_layout.addWidget(self.smooth_spin)
        top_layout.addWidget(QLabel(self.tr("Threshold:")))
        top_layout.addWidget(self.thr_spin)
        top_layout.addWidget(QLabel(self.tr("Filter:")))
        top_layout.addWidget(self.filter_spin)
        top_layout.addWidget(self.zero_label)
        top_layout.addStretch()

        center_layout = QGridLayout()
        center_layout.addWidget(self.low_viewer, 0, 0)
        center_layout.addWidget(self.high_viewer, 0, 1)
        center_layout.addWidget(self.mag_viewer, 1, 0)
        center_layout.addWidget(self.phase_viewer, 1, 1)

        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)
        main_layout.addLayout(center_layout)
        self.setLayout(main_layout)

    def process(self):
        start = time()
        rows, cols, _ = self.spectrum.shape
        mask = smooth_disc(rows, cols, self.split_spin.value(), self.smooth_spin.value())
        threshold = int(self.thr_spin.value() / 100 * 255)
        if threshold > 0:
            mask[self.magnitude0 < threshold] = 0
            zeros = (mask.size - np.count_nonzero(mask)) / mask.size * 100
        else:
            zeros = 0
        self.zero_label.setText(
            self.tr("(zeroed coefficients = {:.2f}%)").format(zeros)
        )

        rows0, cols0, _ = self.image.shape
        low = cv.idft(self.spectrum * np.fft.ifftshift(mask)[:, :, None], flags=cv.DFT_SCALE)
        low_re = np.ascontiguousarray(low[:rows0, :cols0, 0])
        low_im = np.ascontiguousarray(low[:rows0, :cols0, 1])
        del low
        self.low_viewer.update_processed(norm_mat(cv.magnitude(low_re, low_im), to_bgr=True))
        # the high pass is the image minus the low pass (the transform is
        # linear): no second inverse transform
        high_re = cv.subtract(np.ascontiguousarray(self.padded[:rows0, :cols0]), low_re)
        self.high_viewer.update_processed(norm_mat(cv.magnitude(high_re, low_im), to_bgr=True))
        self.magnitude = (self.magnitude0 * mask).astype(np.uint8)
        self.phase = (self.phase0 * mask).astype(np.uint8)
        self.postprocess()
        self.info_message.emit(self.tr(f"Frequency Split = {elapsed_time(start)}"))

    def postprocess(self):
        kernel = 2 * self.filter_spin.value() + 1
        if kernel >= 3:
            magnitude = cv.GaussianBlur(self.magnitude, (kernel, kernel), 0)
            phase = cv.GaussianBlur(self.phase, (kernel, kernel), 0)
            # phase = cv.medianBlur(self.phase, kernel)
        else:
            magnitude = self.magnitude
            phase = self.phase
        self.mag_viewer.update_original(cv.cvtColor(magnitude, cv.COLOR_GRAY2BGR))
        self.phase_viewer.update_original(cv.cvtColor(phase, cv.COLOR_GRAY2BGR))
