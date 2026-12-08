import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QMessageBox,
    QSpinBox,
    QLabel,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QProgressDialog,
    QCheckBox,
)

from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.core.utility import modify_font, pad_image
from gui.sherloq_app.paths import model_path
from gui.sherloq_app.ui.viewer import ImageViewer
from gui.sherloq_app.core import forensics


class MedianWidget(ToolWidget):
    def __init__(self, image, parent=None):
        super(MedianWidget, self).__init__(parent)

        self.variance_spin = QSpinBox()
        self.variance_spin.setRange(0, 100)
        self.variance_spin.setValue(5)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0, 1)
        self.threshold_spin.setValue(0.4)
        self.threshold_spin.setSingleStep(0.01)
        self.showprob_check = QCheckBox(self.tr("Probability map"))
        self.filter_check = QCheckBox(self.tr("Speckle filter"))
        self.filter_check.setChecked(True)
        self.process_button = QPushButton(self.tr("Process"))
        self.avgprob_label = QLabel(self.tr('Press "Process" to start'))

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel(self.tr("Min variance:")))
        top_layout.addWidget(self.variance_spin)
        top_layout.addWidget(QLabel(self.tr("Threshold:")))
        top_layout.addWidget(self.threshold_spin)
        top_layout.addWidget(self.showprob_check)
        top_layout.addWidget(self.filter_check)
        top_layout.addWidget(self.process_button)
        # top_layout.addWidget(self.avgprob_label)
        top_layout.addStretch()

        self.image = image
        self.viewer = ImageViewer(self.image, self.image)
        self.gray = cv.cvtColor(self.image, cv.COLOR_BGR2GRAY)
        self.prob = self.var = None
        self.block = 64
        self.canceled = False
        self.modelfile = model_path(f"median_b{self.block}.json")

        self.process_button.clicked.connect(self.prepare)
        self.variance_spin.valueChanged.connect(self.process)
        self.threshold_spin.valueChanged.connect(self.process)
        self.showprob_check.stateChanged.connect(self.process)
        self.filter_check.stateChanged.connect(self.process)

        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.viewer)
        self.setLayout(main_layout)

    def prepare(self):
        import xgboost as xgb  # loads only when the tool runs

        booster = xgb.Booster()
        try:
            booster.load_model(self.modelfile)
        except xgb.core.XGBoostError:
            QMessageBox.critical(
                self,
                self.tr("Error"),
                self.tr(f'Unable to load model ("{self.modelfile}")!'),
            )
            return
        if booster.num_features() not in forensics.MEDIAN_LAYOUTS:
            QMessageBox.critical(
                self, self.tr("Error"), self.tr("Unknown model format!")
            )
            return

        padded = pad_image(self.gray, self.block)
        rows, cols = padded.shape
        progress = QProgressDialog(
            self.tr("Detecting median filter..."),
            self.tr("Cancel"),
            0,
            ((rows // self.block) + 1) * ((cols // self.block) + 1),
            self,
        )
        progress.canceled.connect(self.cancel)
        progress.setWindowModality(Qt.WindowModal)
        self.canceled = False
        result = forensics.median_probability(
            self.gray,
            booster,
            self.block,
            progress=progress.setValue,
            cancelled=lambda: self.canceled,
        )
        if result is None:
            self.prob = self.var = None
            progress.close()
            return
        self.prob, self.var = result
        progress.close()
        self.process()

    def cancel(self):
        self.canceled = True

    def process(self):
        if self.prob is None:
            return
        mask = self.var < self.variance_spin.value()
        if self.filter_check.isChecked():
            prob = cv.medianBlur(self.prob.astype(np.float32), 3)
        else:
            prob = self.prob.astype(np.float32)
        if self.showprob_check.isChecked():
            output = np.repeat(prob[:, :, np.newaxis], 3, axis=2)
            output[mask] = 0
        else:
            thr = self.threshold_spin.value()
            output = np.zeros((prob.shape[0], prob.shape[1], 3))
            blue, green, red = cv.split(output)
            blue[mask] = 1
            green[prob < thr] = 1
            green[mask] = 0
            red[prob >= thr] = 1
            red[mask] = 0
            output = cv.merge((blue, green, red))
        output = cv.convertScaleAbs(output, None, 255)
        output = cv.resize(output, None, None, self.block, self.block, cv.INTER_LINEAR)
        self.viewer.update_processed(
            np.copy(output[: self.image.shape[0], : self.image.shape[1]])
        )
        avgprob = cv.mean(prob, 1 - mask.astype(np.uint8))[0] * 100
        self.avgprob_label.setText(self.tr(f"Average = {avgprob:.2f}%"))
        modify_font(self.avgprob_label, italic=False, bold=True)
        self.process_button.setEnabled(False)
