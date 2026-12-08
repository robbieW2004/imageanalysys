"""Processing History: the file's likely life story as an ordered timeline.

Collects block grid, compression, resampling and metadata clues into steps,
each with its evidence and strength, plus what the checks cannot see. The
analysis lives in ``gui.sherloq_app.core.history``.
"""

from __future__ import annotations

import html

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout

from gui.sherloq_app.core import history as H
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive

COLORS = {"fact": "#3a7", "strong": "#d33", "moderate": "#e80", "weak": "#999", "unknown": "#999"}


class HistoryWorker(QThread):
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, image, path):
        super().__init__()
        self.image, self.path = image, path

    def run(self):
        try:
            self.result_ready.emit(H.reconstruct(self.image, self.path))
        except Exception as e:  # noqa: BLE001
            self.error.emit(str(e))


def to_html(history: H.History) -> str:
    rows = []
    for i, s in enumerate(history.steps, 1):
        color = COLORS.get(s.strength, "#999")
        rows.append(
            f"<tr><td valign='top' style='padding:6px 10px 6px 0'><b>{i}</b></td>"
            f"<td style='padding:6px 0'><b>{html.escape(s.title)}</b> "
            f"<span style='color:{color}'>[{s.strength}]</span><br>{html.escape(s.detail)}</td></tr>"
        )
    if not rows:
        rows.append("<tr><td>No processing traces found.</td></tr>")
    blind = "".join(f"<li>{html.escape(b)}</li>" for b in history.blind)
    return (
        "<h3>Likely processing history, oldest first</h3>"
        f"<table>{''.join(rows)}</table>"
        "<p><span style='color:#3a7'>fact</span>: read from the file. "
        "<span style='color:#d33'>strong</span> / <span style='color:#e80'>moderate</span> / "
        "<span style='color:#999'>weak</span>: measured from the pixels.</p>"
        f"<h4>Not visible to these checks</h4><ul>{blind}</ul>"
    )


class HistoryWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.image = image
        self.history = None
        self.browser = QTextBrowser()
        self.browser.setHtml("<p>Analysing...</p>")
        copy = QPushButton("Copy as Text")
        copy.clicked.connect(self._copy)
        row = QHBoxLayout()
        row.addWidget(QLabel("Steps are ordered oldest first; metadata can be edited, pixels rarely lie."))
        row.addStretch()
        row.addWidget(copy)
        layout = QVBoxLayout(self)
        layout.addWidget(self.browser)
        layout.addLayout(row)
        self.worker = HistoryWorker(image, filename)
        keep_alive(self.worker)
        self.worker.result_ready.connect(self.show_history)
        self.worker.error.connect(lambda m: self.browser.setHtml(f"<p>Error: {html.escape(m)}</p>"))
        self.worker.start()

    def show_history(self, history):
        self.history = history
        self.browser.setHtml(to_html(history))
        self.info_message.emit(f"Processing history: {len(history.steps)} step(s)")

    def _copy(self):
        if self.history is not None:
            QApplication.clipboard().setText(H.as_text(self.history))
