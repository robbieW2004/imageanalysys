"""Shared pieces of the steganography tools."""

from __future__ import annotations

import html
import os

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QFileDialog


class Worker(QThread):
    """Run ``func(*args)`` off the GUI thread."""

    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, func, *args):
        super().__init__()
        self.func, self.args = func, args

    def run(self):
        try:
            self.result_ready.emit(self.func(*self.args))
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"{type(e).__name__}: {e}")


def is_jpeg(filename: str | None) -> bool:
    if not filename:
        return False
    try:
        with open(filename, "rb") as f:
            return f.read(3) == b"\xff\xd8\xff"
    except OSError:
        return os.path.splitext(filename)[1].lower() in (".jpg", ".jpeg", ".jfif")


def save_bytes(parent, data: bytes, suggested: str) -> str | None:
    """Ask for a file name and write ``data``; the path, or None if cancelled."""
    path, _ = QFileDialog.getSaveFileName(parent, parent.tr("Save extracted data"), suggested)
    if not path:
        return None
    with open(path, "wb") as f:
        f.write(data)
    return path


def hexdump(data: bytes, limit: int = 4096) -> str:
    lines = []
    for i in range(0, min(len(data), limit), 16):
        chunk = data[i : i + 16]
        hx = " ".join(f"{b:02x}" for b in chunk)
        txt = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in chunk)
        lines.append(f"{i:08x}  {hx:<47}  {txt}")
    if len(data) > limit:
        lines.append(f"... {len(data) - limit:,} more bytes")
    return "\n".join(lines)


def esc(text: str) -> str:
    return html.escape(text)
