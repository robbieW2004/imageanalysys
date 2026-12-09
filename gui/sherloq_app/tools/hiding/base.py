"""Shared frame of the Hiding tools: settings, preview, save and verify.

A tool fills a settings form and implements make(), which returns the
hidden result: an image (saved as PNG) or the bytes of a whole file. The
viewer shows the result against the original (or the changes amplified),
Save writes it, and Verify runs Sherloq's own detector for the method on
the result in a worker thread."""

from __future__ import annotations

import html
import os
from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.sherloq_app.core import hide as H
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


@dataclass
class Result:
    data: bytes  # the whole output file
    ext: str  # "png", "jpg", ...
    image: np.ndarray | None  # pixels for the preview (None: same as the cover)
    verify: Callable[[], tuple[bool, str]] | None = None
    note: str = ""


def load_cover(filename: str | None, image: np.ndarray) -> np.ndarray:
    """The cover with its alpha channel when the file has one."""
    raw = cv.imread(filename, cv.IMREAD_UNCHANGED) if filename else None
    if raw is None or raw.dtype != np.uint8 or raw.ndim not in (2, 3):
        return image
    if raw.ndim == 3 and raw.shape[2] not in (3, 4):
        return image
    return raw


def bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    return img[:, :, :3] if img.shape[2] == 4 else img


def changes(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Changed pixels, white on black, with the largest change per pixel
    stretched so a single level shows."""
    if before.shape != after.shape:
        return np.zeros(after.shape[:2] + (3,), np.uint8)
    d = np.abs(after.astype(np.int16) - before.astype(np.int16))
    d = d.max(2) if d.ndim == 3 else d
    out = np.zeros(d.shape, np.uint8)
    out[d > 0] = np.clip(128 + d[d > 0] * 32, 0, 255)
    return cv.cvtColor(out, cv.COLOR_GRAY2BGR)


class HideWidget(ToolWidget):
    title = "Hide"
    explanation = ""

    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.image = image
        self.cover = load_cover(filename, image)
        self.result: Result | None = None
        settings = QWidget()
        self.form = QFormLayout(settings)
        intro = QLabel(self.explanation)
        intro.setWordWrap(True)
        self.form.addRow(intro)
        self.build(self.form)
        self.hide_button = QPushButton(self.tr("Hide"))
        self.hide_button.clicked.connect(self.run)
        self.save_button = QPushButton(self.tr("Save as..."))
        self.save_button.clicked.connect(self.save)
        self.verify_button = QPushButton(self.tr("Verify with the detector"))
        self.verify_button.clicked.connect(self.verify)
        self.diff_check = QCheckBox(self.tr("Show the changes amplified"))
        self.diff_check.toggled.connect(self.refresh)
        buttons = QHBoxLayout()
        for b in (self.hide_button, self.save_button, self.verify_button):
            buttons.addWidget(b)
        buttons.addWidget(self.diff_check)
        buttons.addStretch()
        self.form.addRow(buttons)
        self.status = QLabel(self.tr("Set the options and press Hide. Pixel methods save a PNG: a JPEG save destroys them."))
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.RichText)
        self.form.addRow(self.status)
        self.save_button.setEnabled(False)
        self.verify_button.setEnabled(False)
        self.viewer = ImageViewer(bgr(self.cover), bgr(self.cover))
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(settings)
        left.addStretch()
        layout.addLayout(left, 1)
        layout.addWidget(self.viewer, 2)

    # subclasses ------------------------------------------------------------------
    def build(self, form: QFormLayout) -> None:
        raise NotImplementedError

    def make(self) -> Result:
        raise NotImplementedError

    # common ----------------------------------------------------------------------
    def source_bytes(self) -> bytes:
        if self.filename and os.path.exists(self.filename):
            with open(self.filename, "rb") as f:
                return f.read()
        return H.png_bytes(self.cover)

    def run(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.result = self.make()
        except Exception as e:  # noqa: BLE001, a setting the method cannot honour
            QApplication.restoreOverrideCursor()
            self.result = None
            self.status.setText(f"<b>Cannot hide:</b> {html.escape(str(e))}")
            self.save_button.setEnabled(False)
            self.verify_button.setEnabled(False)
            return
        QApplication.restoreOverrideCursor()
        n = ""
        if self.result.image is not None and self.result.image.shape == self.cover.shape:
            changed = int(np.count_nonzero(np.any((self.result.image != self.cover).reshape(self.cover.shape[0], self.cover.shape[1], -1), axis=2)))
            n = f" {changed:,} pixels changed ({changed / (self.cover.shape[0] * self.cover.shape[1]) * 100:.2f}%)."
        self.status.setText(
            f"Hidden: a {self.result.ext.upper()} of {len(self.result.data):,} bytes.{n} {html.escape(self.result.note)}"
        )
        self.save_button.setEnabled(True)
        self.verify_button.setEnabled(self.result.verify is not None)
        self.refresh()
        self.info_message.emit(f"{self.title}: hidden")

    def refresh(self):
        if self.result is None:
            return
        img = self.result.image if self.result.image is not None else self.cover
        shown = changes(self.cover, img) if self.diff_check.isChecked() else bgr(img)
        self.viewer.update_processed(shown)

    def save(self):
        if self.result is None:
            return
        base = os.path.splitext(os.path.basename(self.filename or "image"))[0]
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Save the image with hidden data"), f"{base}_hidden.{self.result.ext}", f"*.{self.result.ext}"
        )
        if not path:
            return
        with open(path, "wb") as f:
            f.write(self.result.data)
        self.info_message.emit(f"Saved {path}")

    def verify(self):
        if self.result is None or self.result.verify is None:
            return
        self.verify_button.setEnabled(False)
        self.status.setText(self.status.text() + "<br><i>Running the detector...</i>")
        self.worker = Worker(self.result.verify)
        self.worker.result_ready.connect(self.verified)
        self.worker.error.connect(lambda m: QMessageBox.warning(self, self.tr("Verify"), m))
        keep_alive(self.worker)
        self.worker.start()

    def verified(self, res):
        ok, text = res
        head = (
            "<b style='color:#2a2'>The detector finds and reads it.</b>"
            if ok
            else "<b style='color:#d80'>The detector does not read it back.</b>"
        )
        base = self.status.text().split("<br><i>Running")[0]
        self.status.setText(f"{base}<br>{head}<br>{text}")
        self.verify_button.setEnabled(True)


def message_bytes(text: str, file_path: str | None) -> bytes:
    if file_path:
        with open(file_path, "rb") as f:
            return f.read()
    if not text:
        raise ValueError("enter a message or choose a file")
    return text.encode("utf-8")


class FilePicker(QWidget):
    """A button that picks a file and shows its name; clear to use the text."""

    def __init__(self, caption: str, filter_: str = "", parent=None):
        super().__init__(parent)
        self.path: str | None = None
        self.caption, self.filter = caption, filter_
        self.button = QPushButton(caption)
        self.button.clicked.connect(self.pick)
        self.clear = QPushButton("Clear")
        self.clear.clicked.connect(self.reset)
        self.label = QLabel("none")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.button)
        lay.addWidget(self.clear)
        lay.addWidget(self.label, 1)

    def pick(self):
        path, _ = QFileDialog.getOpenFileName(self, self.caption, "", self.filter)
        if path:
            self.path = path
            self.label.setText(os.path.basename(path))

    def reset(self):
        self.path = None
        self.label.setText("none")
