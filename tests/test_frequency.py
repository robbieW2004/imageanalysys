import os

import cv2 as cv
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_frequency_phase_and_split(app):
    from gui.sherloq_app.tools.detail.frequency import FrequencyWidget

    rng = np.random.default_rng(0)
    img = cv.resize(rng.integers(0, 256, (16, 24, 3), np.uint8), (96, 64), interpolation=cv.INTER_CUBIC)
    w = FrequencyWidget(img)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float64)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    # phase in [0, 2 pi) scaled to 0..255, as cv.cartToPolar and the widget give it
    phase = np.mod(np.angle(spectrum), 2 * np.pi)
    expected = (phase - phase.min()) / (phase.max() - phase.min()) * 255
    clear = (np.abs(spectrum) > 1e-3 * np.abs(spectrum).max()) & (np.abs(phase) > 1e-3) & (np.abs(phase - 2 * np.pi) > 1e-3)
    assert np.abs(w.phase0 - expected)[clear].max() < 0.1
    # both pass views cover the image (the padding to a fast DFT size is cut)
    assert w.low_viewer.processed.shape == img.shape and w.high_viewer.processed.shape == img.shape
