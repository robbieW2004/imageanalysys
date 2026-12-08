import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout, QCheckBox, QLabel, QRadioButton

from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer


def channel_map(b, g, r, mode, inclusive):
    """Paint each pixel blue, green or red after the channel that is the
    smallest, middle or largest one ("min", "avg", "max"); with ties
    (``inclusive``) the later of blue, green, red wins, black if none."""
    lt = np.less_equal if inclusive else np.less
    if mode == "min":
        masks = [lt(b, g) & lt(b, r), lt(g, r) & lt(g, b), lt(r, b) & lt(r, g)]
    elif mode == "max":
        masks = [lt(g, b) & lt(r, b), lt(r, g) & lt(b, g), lt(b, r) & lt(g, r)]
    else:
        masks = [
            (lt(r, b) & lt(b, g)) | (lt(g, b) & lt(b, r)),
            (lt(r, g) & lt(g, b)) | (lt(b, g) & lt(g, r)),
            (lt(b, r) & lt(r, g)) | (lt(g, r) & lt(r, b)),
        ]
    label = np.zeros(b.shape, np.uint8)
    for i, m in enumerate(masks, 1):
        label[m] = i
    return cv.merge([(label == i).view(np.uint8) * np.uint8(255) for i in (1, 2, 3)])


class StatsWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super(StatsWidget, self).__init__(parent)

        self.min_radio = QRadioButton(self.tr("Minimum"))
        self.min_radio.setToolTip(self.tr("RGB channel with smallest value"))
        self.min_radio.setChecked(True)
        self.last_radio = self.min_radio
        self.avg_radio = QRadioButton(self.tr("Average"))
        self.avg_radio.setToolTip(self.tr("RGB channel with average value"))
        self.max_radio = QRadioButton(self.tr("Maximum"))
        self.max_radio.setToolTip(self.tr("RGB channel with largest value"))
        self.incl_check = QCheckBox(self.tr("Inclusive"))
        self.incl_check.setToolTip(self.tr("Use not strict inequalities"))

        self.image = image
        self.channels = cv.split(self.image)
        self.maps = {}  # (mode, inclusive) -> image, computed when first shown
        self.viewer = ImageViewer(self.image, self.image)
        self.process()

        self.min_radio.clicked.connect(self.process)
        self.avg_radio.clicked.connect(self.process)
        self.max_radio.clicked.connect(self.process)
        self.incl_check.stateChanged.connect(self.process)

        params_layout = QHBoxLayout()
        params_layout.addWidget(QLabel(self.tr("Mode:")))
        params_layout.addWidget(self.min_radio)
        params_layout.addWidget(self.avg_radio)
        params_layout.addWidget(self.max_radio)
        params_layout.addWidget(self.incl_check)
        params_layout.addStretch()

        main_layout = QVBoxLayout()
        main_layout.addLayout(params_layout)
        main_layout.addWidget(self.viewer)
        self.setLayout(main_layout)

    def map(self, mode, inclusive):
        key = (mode, inclusive)
        if key not in self.maps:
            self.maps[key] = channel_map(*self.channels, mode, inclusive)
        return self.maps[key]

    def process(self):
        inclusive = self.incl_check.isChecked()
        if self.min_radio.isChecked():
            result = self.map("min", inclusive)
            self.last_radio = self.min_radio
        elif self.max_radio.isChecked():
            result = self.map("max", inclusive)
            self.last_radio = self.max_radio
        elif self.avg_radio.isChecked():
            result = self.map("avg", inclusive)
            self.last_radio = self.avg_radio
        else:
            self.last_radio.setChecked(True)
            return
        self.viewer.update_processed(result)
