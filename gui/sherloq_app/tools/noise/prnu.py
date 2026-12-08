import os

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QDoubleSpinBox,
    QSpinBox,
    QTabWidget,
)
import csv
import numpy as np
import h5py
import cv2
from PIL import Image

from gui.sherloq_app.core import prnu
from gui.sherloq_app.core import prnu_cluster
from gui.sherloq_app.core.utility import norm_mat
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


def load_sensor_gray(path: str) -> np.ndarray:
    """Read an image as luminance in sensor orientation (EXIF rotation ignored)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Cannot read: {path}")
    return prnu.to_gray(img)


def image_shape(path: str):
    """(rows, cols) from the file header without decoding pixels."""
    try:
        with Image.open(path) as im:
            w, h = im.size
        return h, w
    except Exception:
        return None


class PrnuWorker(QThread):
    """Builds or updates fingerprints and matches the query image, off the UI thread."""

    progress = Signal(int, str)
    result_ready = Signal(list)
    error = Signal(str)
    cancelled = Signal()

    def __init__(
        self, image: np.ndarray, hdf5_path: str, dataset_dir: str | None = None
    ) -> None:
        super().__init__()
        self.image = image
        self.hdf5_path = hdf5_path
        self.dataset_dir = dataset_dir
        self.cancel_flag = False

    def request_cancel(self):
        """Safe to call from any thread. Stops at the next image boundary."""
        self.cancel_flag = True

    def _build(self) -> bool:
        """Add new or changed cameras from the dataset to the HDF5 file.

        Returns False if cancelled or nothing usable was found.
        """
        self.progress.emit(2, "Scanning dataset folder")
        camera_images = prnu.scan_dataset(self.dataset_dir)
        if not camera_images:
            self.error.emit(
                f"No usable images found in:\n{self.dataset_dir}\n\n"
                "Expected names like <camera>_<index>.jpg, "
                "at least 2 images per camera."
            )
            return False

        os.makedirs(os.path.dirname(os.path.abspath(self.hdf5_path)), exist_ok=True)
        n_cams = len(camera_images)
        for cam_idx, (cam, paths) in enumerate(camera_images.items()):
            cam_start = 5 + int(60 * cam_idx / n_cams)
            cam_end = 5 + int(60 * (cam_idx + 1) / n_cams)
            tag = f"[{cam_idx + 1}/{n_cams}] {cam}"

            new_hash = prnu.folder_hash(paths)
            with h5py.File(self.hdf5_path, "a") as f:
                if (
                    cam in f
                    and f[cam].attrs.get("folder_hash", "") == new_hash
                    and f[cam].attrs.get("method", "") == prnu.METHOD_ID
                ):
                    self.progress.emit(cam_end, f"{tag} unchanged, skipped")
                    continue

            shapes = {p: image_shape(p) for p in paths}
            ref = prnu.dominant_shape([s for s in shapes.values() if s])
            usable = [p for p in paths if shapes[p] == ref]
            acc = prnu.FingerprintAccumulator()
            for img_idx, path in enumerate(usable):
                if self.cancel_flag:
                    self.cancelled.emit()
                    return False
                pct = cam_start + int((cam_end - cam_start) * (img_idx + 1) / len(usable))
                self.progress.emit(pct, f"{tag} image {img_idx + 1}/{len(usable)}")
                try:
                    acc.add(load_sensor_gray(path))
                except Exception as e:
                    print(f"PRNU: skipped {path}: {e}")

            fp = acc.result()
            if fp is None:
                continue
            with h5py.File(self.hdf5_path, "a") as f:
                if cam in f:
                    del f[cam]
                grp = f.create_group(cam)
                grp.create_dataset(
                    "fingerprint", data=fp, dtype=np.float32,
                    compression="gzip", compression_opts=4,
                )
                grp.attrs["n_images"] = len(paths)
                grp.attrs["n_used"] = acc.count
                grp.attrs["shape"] = list(fp.shape)
                grp.attrs["folder_hash"] = new_hash
                grp.attrs["method"] = prnu.METHOD_ID
            self.progress.emit(
                cam_end, f"{tag} saved ({acc.count}/{len(paths)} images used)"
            )
        return True

    def run(self):
        try:
            if self.dataset_dir and not self._build():
                return
            if not os.path.exists(self.hdf5_path):
                self.error.emit("No fingerprints file and no dataset folder.")
                return

            self.progress.emit(66, "Extracting noise residual from query image")
            gray = prnu.to_gray(self.image)

            results, skipped = [], []
            with h5py.File(self.hdf5_path, "r") as f:
                cams = list(f.keys())
                for i, cam in enumerate(cams):
                    if self.cancel_flag:
                        self.cancelled.emit()
                        return
                    self.progress.emit(70 + int(28 * (i + 1) / max(len(cams), 1)), f"Matching: {cam}")
                    if f[cam].attrs.get("method", "") != prnu.METHOD_ID:
                        skipped.append(f"{cam} (old format, rebuild from dataset)")
                        continue
                    score = prnu.match(gray, f[cam]["fingerprint"][:])
                    if score is None:
                        skipped.append(f"{cam} (resolution differs)")
                    else:
                        results.append((cam, score))

            if not results:
                msg = "No comparable fingerprints."
                if skipped:
                    msg += "\n\nSkipped:\n" + "\n".join(skipped)
                self.error.emit(msg)
                return
            results.sort(key=lambda x: x[1], reverse=True)
            note = f" ({len(skipped)} skipped: {', '.join(skipped)})" if skipped else ""
            self.progress.emit(100, "Identification complete." + note)
            self.result_ready.emit(results)

        except Exception as e:
            self.error.emit(str(e))


class LocalizeWorker(QThread):
    """Computes the PRNU tampering map for one camera off the UI thread."""

    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image: np.ndarray, hdf5_path: str, camera: str) -> None:
        super().__init__()
        self.image = image
        self.hdf5_path = hdf5_path
        self.camera = camera

    def run(self):
        try:
            with h5py.File(self.hdf5_path, "r") as f:
                fp = f[self.camera]["fingerprint"][:]
            gray = prnu.to_gray(self.image)
            out = prnu.localization_map(gray, fp)
            if out is None:
                self.error.emit("Image and fingerprint resolutions differ.")
                return
            rho, reliable, score = out
            self.result_ready.emit((prnu.tamper_score(rho, reliable), reliable, score))
        except Exception as e:
            self.error.emit(str(e))


def render_tamper_map(tamper: np.ndarray, reliable: np.ndarray) -> np.ndarray:
    """Colour map: blue = camera pattern present, red = absent, gray = unreliable."""
    heat = cv2.applyColorMap((tamper * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat[~reliable] = 127
    return heat


def list_images(folder: str) -> list[str]:
    out = []
    for dirpath, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in prnu.IMAGE_EXTENSIONS:
                out.append(os.path.join(dirpath, f))
    return sorted(out)


class ClusterWorker(QThread):
    """Groups the images of a folder by source camera, off the UI thread."""

    progress = Signal(int, str)
    result_ready = Signal(object)
    error = Signal(str)
    cancelled = Signal()

    def __init__(self, paths: list[str], threshold: float, crop: int) -> None:
        super().__init__()
        self.paths = paths
        self.threshold = threshold
        self.crop = crop
        self.cancel_flag = False

    def request_cancel(self):
        self.cancel_flag = True

    def run(self):
        try:
            res = prnu_cluster.cluster_images(
                lambda i: load_sensor_gray(self.paths[i]),
                len(self.paths),
                threshold=self.threshold,
                crop=self.crop,
                progress=self.progress.emit,
                cancelled=lambda: self.cancel_flag,
            )
            if res is None:
                self.cancelled.emit()
            else:
                self.result_ready.emit(res)
        except Exception as e:
            self.error.emit(str(e))


class ClusterPage(QWidget):
    """Blind grouping of a folder of images by source camera."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.folder = None
        self.paths: list[str] = []
        self.result = None
        self.worker = None

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Groups the images of a folder by the camera sensor that took them, "
            "without any labels. Images are compared only with images of the same "
            "resolution (or rotated by 90 degrees)."
        )
        intro.setWordWrap(True)

        folder_row = QHBoxLayout()
        self.folder_label = QLabel("No folder selected")
        self.folder_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        browse = QPushButton("Select Folder")
        browse.clicked.connect(self._browse)
        folder_row.addWidget(QLabel("Folder:"))
        folder_row.addWidget(self.folder_label)
        folder_row.addWidget(browse)

        params = QHBoxLayout()
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(1, 100000)
        self.threshold.setDecimals(0)
        self.threshold.setValue(prnu.PCE_THRESHOLD)
        self.threshold.setToolTip(
            "Two groups merge when the mean PCE between all their images exceeds this value."
        )
        self.crop = QSpinBox()
        self.crop.setRange(128, 4096)
        self.crop.setSingleStep(128)
        self.crop.setValue(prnu_cluster.DEFAULT_CROP)
        self.crop.setSuffix(" px")
        self.crop.setToolTip(
            "Side of the centred square used from every image. Larger is more "
            "reliable but slower (pair cost grows with the square of this value)."
        )
        params.addWidget(QLabel("PCE threshold:"))
        params.addWidget(self.threshold)
        params.addWidget(QLabel("Centre crop:"))
        params.addWidget(self.crop)
        params.addStretch()

        buttons = QHBoxLayout()
        self.run_button = QPushButton("Group Images")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._run)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        self.export_button = QPushButton("Export CSV")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.export_button)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status = QLabel("Ready.")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Group", "Images", "Mean PCE", "Min PCE", "Files"])
        header = self.table.horizontalHeader()
        for col in range(4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)

        layout.addWidget(intro)
        layout.addLayout(folder_row)
        layout.addLayout(params)
        layout.addLayout(buttons)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.table, 1)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder", os.path.expanduser("~"))
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder: str):
        self.folder = folder
        self.paths = list_images(folder)
        self.folder_label.setText(f"{folder}  ({len(self.paths)} images)")
        self.folder_label.setToolTip(folder)
        self.run_button.setEnabled(len(self.paths) >= 2)

    def _run(self):
        n = len(self.paths)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.table.setRowCount(0)
        self.status.setText(f"Processing {n} images, {n * (n - 1) // 2} pairs ...")
        self.worker = ClusterWorker(self.paths, self.threshold.value(), self.crop.value())
        keep_alive(self.worker)
        self.worker.progress.connect(self._on_progress)
        self.worker.result_ready.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.start()

    def _cancel(self):
        if self.worker and self.worker.isRunning():
            self.worker.request_cancel()
            self.cancel_button.setEnabled(False)

    def _idle(self):
        self.run_button.setEnabled(len(self.paths) >= 2)
        self.cancel_button.setEnabled(False)

    def _on_progress(self, pct, msg):
        self.progress.setValue(pct)
        self.status.setText(msg)

    def _on_cancelled(self):
        self._idle()
        self.progress.setValue(0)
        self.status.setText("Cancelled.")

    def _on_error(self, msg):
        self._idle()
        self.status.setText(f"Error: {msg}")

    def _on_result(self, res):
        self._idle()
        self.result = res
        self.export_button.setEnabled(True)
        self.table.setRowCount(len(res.clusters))
        for row, members in enumerate(res.clusters):
            mean, low = res.cluster_stats(members)
            names = [os.path.relpath(self.paths[i], self.folder) for i in members]
            cells = [
                str(row + 1),
                str(len(members)),
                "" if np.isnan(mean) else f"{mean:.1f}",
                "" if np.isnan(low) else f"{low:.1f}",
                ", ".join(names),
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col < 4:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 4:
                    item.setToolTip("\n".join(names))
                self.table.setItem(row, col, item)
        multi = sum(1 for c in res.clusters if len(c) > 1)
        msg = f"{multi} group(s) with 2 or more images, {len(res.clusters) - multi} single image(s)"
        if res.errors:
            msg += f", {len(res.errors)} unreadable file(s)"
        self.status.setText(msg + ".")

    def _export(self):
        if not self.result:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Groups", "camera_groups.csv", "CSV Files (*.csv)")
        if path:
            write_cluster_csv(path, self.paths, self.result)
            self.status.setText(f"Exported to {path}")


def write_cluster_csv(path: str, paths: list[str], res) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "group", "group_size", "error"])
        for i, p in enumerate(paths):
            label = res.labels[i]
            size = len(res.clusters[label]) if label >= 0 else 0
            w.writerow([p, label + 1 if label >= 0 else "", size, res.errors.get(i, "")])


class PrnuWidget(ToolWidget):
    def __init__(self, filename: str, image: np.ndarray, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.image = image
        self.hdf5_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "fingerprints", "prnu.h5"
        )
        self.dataset_dir = None
        self.worker = None
        self.loc_worker = None
        self._h5_existed = False
        self._on_start()
        self._check_hdf5()

    def _on_start(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        tabs = QTabWidget()
        outer.addWidget(tabs)
        identify_page = QWidget()
        main_layout = QVBoxLayout(identify_page)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        hdf5_layout = QHBoxLayout()
        self.hdf5_label = QLabel(self.hdf5_path)
        self.hdf5_label.setToolTip(self.hdf5_path)
        self.hdf5_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        browse_h5_button = QPushButton("Browse")
        browse_h5_button.setFixedWidth(90)
        browse_h5_button.clicked.connect(self._browse_hdf5)
        hdf5_layout.addWidget(QLabel("Fingerprints (.h5):"))
        hdf5_layout.addWidget(self.hdf5_label)
        hdf5_layout.addWidget(browse_h5_button)

        self.stack = QStackedWidget()

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status_label = QLabel("Ready.")

        # index 0 (h5 found)
        found_widget = QWidget()
        found_layout = QVBoxLayout(found_widget)
        found_layout.setContentsMargins(0, 0, 0, 0)
        self.found_label = QLabel()
        self.found_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.found_label.setStyleSheet("color: #1a7f1a; font-weight: bold;")
        self.identify_button = QPushButton("Identify Camera Source")
        self.identify_button.setFixedHeight(34)
        self.identify_button.clicked.connect(self._identify)

        self.update_button = QPushButton("Add Or Update Cameras From Dataset")
        self.update_button.setToolTip(
            "Select a dataset folder. New or changed cameras are added to the "
            "fingerprints file, unchanged ones are skipped, then identification runs."
        )
        self.update_button.clicked.connect(self._update_from_dataset)

        found_layout.addWidget(self.found_label)
        found_layout.addWidget(self.identify_button)
        found_layout.addWidget(self.update_button)

        # index 1 (there is no h5)
        not_found_widget = QWidget()
        nf_layout = QVBoxLayout(not_found_widget)
        nf_layout.setContentsMargins(0, 0, 0, 0)
        default_label = QLabel(
            "No fingerprints database found.\n"
            "Select your camera image dataset folder to generate fingerprints, then identification runs automatically."
        )
        default_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        default_label.setStyleSheet("color: #b85c00;")

        dataset_layout = QHBoxLayout()
        self.dataset_label = QLabel("No folder selected")
        self.dataset_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        browse_dataset_button = QPushButton("Select Dataset")
        browse_dataset_button.setFixedWidth(130)
        browse_dataset_button.clicked.connect(self._browse_dataset)
        dataset_layout.addWidget(QLabel("Dataset folder:"))
        dataset_layout.addWidget(self.dataset_label)
        dataset_layout.addWidget(browse_dataset_button)

        gen_fp_layout = QHBoxLayout()
        self.gen_fp_button = QPushButton("Generate Fingerprints And Identify")
        self.gen_fp_button.setFixedHeight(34)
        self.gen_fp_button.setEnabled(False)
        self.gen_fp_button.clicked.connect(self._identify)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setFixedHeight(34)
        self.cancel_button.setFixedWidth(100)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setStyleSheet("""
            QPushButton          { color: #aaaaaa; font-weight: bold;
                                   background-color: #e8e8e8;
                                   border: 1px solid #cccccc; border-radius: 4px; }
            QPushButton:enabled  { color: #c0392b; background-color: #fdecea;
                                   border: 1px solid #e74c3c; }
            QPushButton:enabled:hover   { background-color: #f5b7b1; }
            QPushButton:enabled:pressed { background-color: #e74c3c; color: white; }
        """)
        self.cancel_button.clicked.connect(self._cancel)
        gen_fp_layout.addWidget(self.gen_fp_button)
        gen_fp_layout.addWidget(self.cancel_button)

        nf_layout.addWidget(default_label)
        nf_layout.addLayout(dataset_layout)
        nf_layout.addLayout(gen_fp_layout)

        self.stack.addWidget(found_widget)
        self.stack.addWidget(not_found_widget)

        # result of identification
        res_box = QGroupBox("Identification Results")
        res_layout = QVBoxLayout(res_box)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Rank", "Camera", "PCE", "Confidence"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        res_layout.addWidget(self.table)

        self.verdict = QLabel("")
        self.verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vf = QFont()
        vf.setPointSize(10)
        vf.setBold(True)
        self.verdict.setFont(vf)

        main_layout.addLayout(hdf5_layout)
        main_layout.addWidget(self.hline())
        main_layout.addWidget(self.stack)
        main_layout.addWidget(self.progress)
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(res_box)
        main_layout.addWidget(self.verdict)
        main_layout.addWidget(self._localization_box(), 1)

        tabs.addTab(identify_page, "Identify Camera")
        tabs.addTab(ClusterPage(), "Group Folder By Camera")

    def _localization_box(self) -> QGroupBox:
        box = QGroupBox("Tampering Localization")
        layout = QVBoxLayout(box)
        self.localize_button = QPushButton("Show Tampering Map For Selected Camera")
        self.localize_button.setToolTip(
            "Sliding window (up to 128x128) correlation between the image noise and the "
            "selected camera fingerprint.\n"
            "Blue: camera pattern present. Red: pattern absent (possible splicing "
            "or retouching).\n"
            "Gray: too dark or saturated to judge. Strong texture also lowers the "
            "correlation, so red areas are leads to inspect, not proof."
        )
        self.localize_button.setEnabled(False)
        self.localize_button.clicked.connect(self._localize)
        self.loc_viewer = ImageViewer(
            self.image, np.full_like(self.image, 127), "PRNU tampering map", export=True
        )
        layout.addWidget(self.localize_button)
        layout.addWidget(self.loc_viewer)
        return box

    def _selected_camera(self) -> str | None:
        row = self.table.currentRow()
        row = 0 if row < 0 else row
        item = self.table.item(row, 1)
        return item.text() if item else None

    def _localize(self):
        cam = self._selected_camera()
        if not cam:
            return
        self.localize_button.setEnabled(False)
        self.status_label.setText(f"Computing tampering map for {cam} ...")
        self.loc_worker = LocalizeWorker(self.image, self.hdf5_path, cam)
        keep_alive(self.loc_worker)
        self.loc_worker.result_ready.connect(lambda r: self._on_localized(cam, r))
        self.loc_worker.error.connect(self._on_localize_error)
        self.loc_worker.start()

    def _on_localized(self, cam, res):
        tamper, reliable, score = res
        self.loc_viewer.update_processed(render_tamper_map(tamper, reliable))
        self.localize_button.setEnabled(True)
        note = "" if score >= prnu.PCE_THRESHOLD else (
            "  Warning: PCE below threshold, this camera probably did not take "
            "the image, so the map is meaningless."
        )
        self.status_label.setText(f"Tampering map for {cam} (PCE {score:.1f}).{note}")
        self.info_message.emit(f"PRNU: tampering map computed for {cam}")

    def _on_localize_error(self, msg):
        self.localize_button.setEnabled(True)
        self.status_label.setText(f"Localization error: {msg}")

    def _browse_hdf5(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Fingerprints File",
            os.path.dirname(self.hdf5_path),
            "HDF5 Files (*.h5)",
        )

        if path:
            self.hdf5_path = path
            self.hdf5_label.setText(path)
            self.hdf5_label.setToolTip(path)
            self._check_hdf5()

    def _check_hdf5(self):
        if os.path.exists(self.hdf5_path):
            try:
                with h5py.File(self.hdf5_path, "r") as f:
                    n = len(f.keys())
                self.found_label.setText(
                    f"{n} camera fingerprint(s) ready\n{self.hdf5_path}"
                )
            except Exception:
                self.found_label.setText("Fingerprints file found")
            self.stack.setCurrentIndex(0)
            self.status_label.setText("Fingerprints loaded. Press Identify to run.")
        else:
            self.stack.setCurrentIndex(1)

    def _identify(self):
        if self.image is None:
            QMessageBox.warning(self, "No Image", "No Image loaded in Sherloq")
            return
        if not os.path.exists(self.hdf5_path) and not self.dataset_dir:
            QMessageBox.warning(
                self,
                "Dataset required",
                "No fingerprints file and no dataset folder selected",
            )
            return

        self._set_busy(True)
        self.table.setRowCount(0)
        self.verdict.setText("")
        self.progress.setValue(0)
        self.info_message.emit("PRNU identification is running ...")

        self._h5_existed = os.path.exists(self.hdf5_path)
        self.worker = PrnuWorker(self.image, self.hdf5_path, self.dataset_dir)
        keep_alive(self.worker)
        self.worker.progress.connect(self._on_progress)
        self.worker.result_ready.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.start()

    def _set_busy(self, busy: bool):
        """Toggle buttons correctly for running vs idle state"""
        self.identify_button.setEnabled(not busy)
        self.update_button.setEnabled(not busy)
        self.localize_button.setEnabled(not busy and self.table.rowCount() > 0)
        self.gen_fp_button.setEnabled(not busy and bool(self.dataset_dir))
        self.cancel_button.setEnabled(busy)

    def _browse_dataset(self) -> bool:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Camera Image Dataset Folder", os.path.expanduser("~")
        )
        if folder:
            self.dataset_dir = folder
            self.dataset_label.setText(folder)
            self.dataset_label.setToolTip(folder)
            self.gen_fp_button.setEnabled(True)
        return bool(folder)

    def _update_from_dataset(self):
        if self._browse_dataset():
            self._identify()

    def _cancel(self):
        """Request cancellation, worker stops at next image boundary."""
        if self.worker and self.worker.isRunning():
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Cancelling, finishing current image ...")
            self.worker.request_cancel()

    def _on_progress(self, pct, msg):
        self.progress.setValue(pct)
        self.status_label.setText(msg)

    def _on_finished(self, res):
        self._set_busy(False)
        self.progress.setValue(100)
        if self.stack.currentIndex() == 1 and os.path.exists(self.hdf5_path):
            self._check_hdf5()

        if not res:
            self.status_label.setText("No results.")
            return

        top = res[0][1]
        sec = res[1][1] if len(res) > 1 else 0.0
        # a match far above the runner up is unambiguous
        strong = top >= prnu.PCE_THRESHOLD and top >= 10 * max(sec, prnu.PCE_THRESHOLD)

        self.table.setRowCount(len(res))
        self.localize_button.setEnabled(True)
        for row, (cam, score) in enumerate(res):
            if score >= prnu.PCE_THRESHOLD:
                conf = "Strong" if (row == 0 and strong) else "Match"
            else:
                conf = "No match"
            items = [
                QTableWidgetItem(str(row + 1)),
                QTableWidgetItem(cam),
                QTableWidgetItem(f"{score:.1f}"),
                QTableWidgetItem(conf),
            ]
            for item in items:
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if row == 0 and score >= prnu.PCE_THRESHOLD:
                for item in items:
                    item.setBackground(QColor(200, 255, 200))
            for col, item in enumerate(items):
                self.table.setItem(row, col, item)

        if top < prnu.PCE_THRESHOLD:
            self.verdict.setText("Camera is not found in database")
            self.verdict.setStyleSheet("color: #8e44ad; font-weight: bold;")
            self.status_label.setText(
                "The source camera may not be in the fingerprint database."
            )
            self.info_message.emit("PRNU: camera is not in database.")
            return

        self.verdict.setText(f"Predicted source camera:  {res[0][0]}   ")
        self.verdict.setStyleSheet(
            "color: #1a7f1a;" if strong else "color: #c47a00;"
        )
        self.info_message.emit(f"PRNU: predicted camera -> {res[0][0]}")

    def _on_cancelled(self):
        if self.worker:
            self.worker.wait()

        # only discard a file this run created; an existing database keeps
        # every camera that was completed before the cancel
        if not self._h5_existed and os.path.exists(self.hdf5_path):
            try:
                os.remove(self.hdf5_path)
            except Exception:
                self.status_label.setText("Could not delete partial HDF5")
                self._set_busy(False)
                return

        self.progress.setValue(0)
        self.table.setRowCount(0)
        self.verdict.setText("")
        self._set_busy(False)
        self._check_hdf5()

    def _on_error(self, msg):
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText(f"Error: {msg}")
        QMessageBox.critical(self, "PRNU Error", msg)
        self.info_message.emit("PRNU identification failed.")

    @staticmethod
    def hline():
        """
        Create and return a horizontal separator line widget.
        """
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line
