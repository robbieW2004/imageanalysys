"""Content Credentials: the C2PA manifest of a JPEG, its declared source and
edit actions, and whether the file still matches what was signed."""

from __future__ import annotations

import html

from PySide6.QtWidgets import QTextBrowser, QVBoxLayout

from gui.sherloq_app.core import c2pa
from gui.sherloq_app.ui.tools import ToolWidget

GOOD, BAD, GREY = "#2a7", "#d22", "#888"


def to_html(cred: c2pa.Credentials) -> str:
    if not cred.present:
        return (
            "<h3>No Content Credentials</h3><p>This file carries no C2PA manifest. Most photos have none; "
            "re-saving in software that does not support C2PA also removes it, so its absence proves nothing.</p>"
        )
    m = cred.active
    if m is None:
        return "<h3>Unreadable Content Credentials</h3><p>A C2PA store is present but holds no readable manifest.</p>"
    rows = []

    def row(k, v, color=None):
        style = f" style='color:{color}'" if color else ""
        rows.append(f"<tr><td valign='top'><b>{html.escape(k)}</b></td><td{style}>{html.escape(v)}</td></tr>")

    st = cred.source_type
    if st:
        ai = st in ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia")
        row("Declared source", c2pa.AI_SOURCE_TYPES.get(st, st), BAD if ai else None)
    row("Title", m.title or "")
    if cred.container:
        row("Stored in", f"{cred.container} file")
    row("Written by", m.generator or "unknown")
    row("Signed by", f"{m.signer or 'unknown'} (issuer {m.issuer or 'unknown'}), {m.alg or ''}")
    for a in m.actions:
        bits = [a.action.replace("c2pa.", "")]
        if a.software:
            bits.append(f"by {a.software}")
        if a.when:
            bits.append(f"at {a.when}")
        if a.description:
            bits.append(f"({a.description})")
        row("Action", " ".join(bits))
    for ing in m.ingredients:
        row("Ingredient", ing)
    if cred.hash_ok is not None:
        row("Data hash", cred.hash_detail, GOOD if cred.hash_ok else BAD)
    elif cred.hash_detail:
        row("Data hash", cred.hash_detail, GREY)
    row("Signature", cred.signature_detail, {True: GOOD, False: BAD, None: GREY}[cred.signature_ok])
    for e in m.errors:
        row("Parse problem", e, GREY)
    earlier = len(cred.manifests) - 1
    note = f"<p>{earlier} earlier manifest(s) in the store record previous versions.</p>" if earlier > 0 else ""
    return (
        "<h3>C2PA Content Credentials</h3><table cellspacing='0' cellpadding='4'>"
        + "".join(rows)
        + "</table>"
        + note
        + "<p><i>The signer's certificate is not checked against a trust list: a valid signature shows who "
        "signed and that nothing changed since, not that the signer is trustworthy or the content true.</i></p>"
    )


class CredentialsWidget(ToolWidget):
    def __init__(self, filename, parent=None):
        super().__init__(parent)
        browser = QTextBrowser()
        try:
            self.credentials = c2pa.read(filename)
            browser.setHtml(to_html(self.credentials))
        except Exception as e:  # a damaged store must not crash the tool
            self.credentials = None
            browser.setHtml(f"<h3>Unreadable Content Credentials</h3><p>{html.escape(str(e))}</p>")
        layout = QVBoxLayout(self)
        layout.addWidget(browser)
