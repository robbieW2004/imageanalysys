"""Text Steganography: messages hidden in the file's text fields.

Lists every text field (file name, EXIF including the XP tags, IPTC, XMP,
PNG text chunks, comments) with invisible characters made visible, and
decodes tag character smuggling, variation selector runs, StegCloak and
other zero width encodings, SNOW whitespace and homoglyph substitution."""

from __future__ import annotations

import html

from PySide6.QtWidgets import QFileDialog, QPushButton, QTabWidget, QTextBrowser, QVBoxLayout

from gui.sherloq_app.core import stego_text as T
from gui.sherloq_app.ui.tools import ToolWidget


def findings_html(rep: T.TextReport) -> str:
    if not rep.hidden:
        parts = [
            f"<p><b>No hidden text found</b> in {len(rep.fields)} text fields or in the raw bytes. Encrypted zero width "
            "streams are still reported; hiding schemes that use ordinary visible characters (word choice, "
            "acrostics) are not detected.</p>"
        ]
    else:
        parts = [f"<p><b style='color:#d22'>Hidden text found in {len(rep.hidden)} place{'s' if len(rep.hidden) > 1 else ''}.</b></p>"]
    for h in rep.hidden:
        msg = (
            f"<pre style='white-space:pre-wrap'>{html.escape(h.decoded)}</pre>"
            if h.decoded
            else "<i>No readable message decodes.</i>"
        )
        extra = f"<br>{html.escape(h.note)}" if h.note else ""
        payload = f"<br>Payload ({len(h.payload)} bytes): <code>{h.payload[:48].hex(' ')}</code>" if h.payload and not h.decoded else ""
        parts.append(
            f"<p><b>{html.escape(h.source)}</b>: {html.escape(h.method)}, {h.count} carriers.{extra}{payload}</p>{msg}"
        )
    if rep.benign:
        parts.append("<p><i>" + "<br>".join(html.escape(b) for b in rep.benign) + "</i></p>")
    return "".join(parts)


def fields_html(rep: T.TextReport) -> str:
    if not rep.fields:
        return "<p>No text fields.</p>"
    rows = "".join(
        f"<tr><td valign='top'><b>{html.escape(f.source)}</b></td>"
        f"<td><pre style='white-space:pre-wrap;margin:0'>{html.escape(T.visible(f.text))}</pre></td></tr>"
        for f in rep.fields
    )
    return (
        "<p>Invisible characters are shown in ⟦brackets⟧, trailing spaces as dots.</p>"
        f"<table cellspacing='4'>{rows}</table>"
    )


class TextStegoWidget(ToolWidget):
    def __init__(self, filename, image=None, parent=None):
        super().__init__(parent)
        self.rep = T.check_file(filename) if filename else T.TextReport()
        tabs = QTabWidget()
        found = QTextBrowser()
        found.setHtml(findings_html(self.rep))
        tabs.addTab(found, self.tr("Findings ({})").format(len(self.rep.hidden)))
        fields = QTextBrowser()
        fields.setHtml(fields_html(self.rep))
        tabs.addTab(fields, self.tr("Text fields ({})").format(len(self.rep.fields)))
        self.save_button = QPushButton(self.tr("Save decoded messages..."))
        self.save_button.setEnabled(any(h.decoded or h.payload for h in self.rep.hidden))
        self.save_button.clicked.connect(self.save)
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(self.save_button)
        self.info_message.emit(f"Text steganography: {len(self.rep.hidden)} findings")

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save decoded messages"), "hidden_text.txt", "Text (*.txt)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            for h in self.rep.hidden:
                f.write(f"== {h.source}: {h.method}\n")
                f.write((h.decoded if h.decoded else f"payload hex: {h.payload.hex()}") + "\n\n")
