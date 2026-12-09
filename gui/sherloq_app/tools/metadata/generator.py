"""Generator Metadata: the generation recipe that diffusion front ends store in their images.

Shows the generator, prompt, seed, sampler, models, the images the recipe
loaded and what it did with them (image to image, inpainting, face swap),
whether the size still matches, and every raw text field. Also reads the
stealth pnginfo copy hidden in the lowest bits of the alpha or colour
channels, and shows that bit plane."""

from __future__ import annotations

import html

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import QPlainTextEdit, QTabWidget, QTextBrowser, QVBoxLayout

from gui.sherloq_app.core import gen_metadata as G
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

COLOURS = {G.FACE: "#b0b", G.GENERATED: "#d22", G.INCONSISTENT: "#d22", G.EDITED: "#d80", G.INFO: "#468"}


def recipe_html(rep: G.GenReport) -> str:
    if rep.tool is None:
        return ("<p><b>No generation settings found.</b> None were written, or they were stripped (most image hosts "
                "remove text chunks): absence proves nothing.</p>")
    parts = [f"<h3>{html.escape(rep.tool)}</h3>"]
    for sev, title, detail in sorted(rep.findings, key=lambda f: G.SEVERITY_ORDER.index(f[0])):
        parts.append(f'<p><b style="color:{COLOURS.get(sev, "#000")}">[{sev}] {html.escape(title)}</b><br>{html.escape(detail)}</p>')
    rows = "".join(
        f"<tr><td valign='top'><b>{html.escape(str(k))}</b></td><td>{html.escape(str(v))}</td></tr>" for k, v in rep.fields.items()
    )
    if rep.models:
        rows += "<tr><td valign='top'><b>Models</b></td><td>" + "<br>".join(html.escape(m) for m in rep.models) + "</td></tr>"
    if rep.inputs:
        rows += "<tr><td valign='top'><b>Loaded images</b></td><td>" + "<br>".join(html.escape(m) for m in rep.inputs) + "</td></tr>"
    parts.append(f"<table cellspacing='4'>{rows}</table>")
    parts.append("<p><i>Text fields are easy to edit or copy into another file; the recipe shows how the image was "
                 "claimed to be made. Loaded image names point to the material a result was made from.</i></p>")
    return "".join(parts)


def lsb_view(image: np.ndarray, rep: G.GenReport) -> np.ndarray:
    """The lowest bit plane of the channel stealth pnginfo used (alpha, or R, G and B)."""
    if rep.stealth and "png" in rep.stealth and image.ndim == 3 and image.shape[2] == 4:
        return cv.cvtColor((image[..., 3] & 1) * 255, cv.COLOR_GRAY2BGR)
    return ((image[..., :3] & 1) * 255).astype(np.uint8)


class GeneratorWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        raw = cv.imread(filename, cv.IMREAD_UNCHANGED) if filename else None
        self.rep = G.check_file(filename, image)
        tabs = QTabWidget()
        text = QTextBrowser()
        text.setHtml(recipe_html(self.rep))
        tabs.addTab(text, self.tr("Recipe"))
        fields = QPlainTextEdit()
        fields.setReadOnly(True)
        fields.setPlainText("\n\n".join(f"=== {k} ===\n{v}" for k, v in self.rep.texts.items()) or "No text fields.")
        tabs.addTab(fields, self.tr("Text fields ({})").format(len(self.rep.texts)))
        if self.rep.stealth and raw is not None and raw.ndim == 3:
            tabs.addTab(ImageViewer(image, lsb_view(raw, self.rep)), self.tr("Hidden bit plane"))
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        self.info_message.emit(f"Generator metadata: {self.rep.tool or 'none'}")
