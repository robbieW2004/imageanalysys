"""XMP Edit History: the editing record that software writes into the XMP metadata.

Lists the findings (generated content, pasted documents, pixel edits,
metadata only saves, disagreements with the EXIF), the save history, the
document ancestors and placed documents, draws the spot healing, clone and
local correction areas recorded by Camera Raw or Lightroom on the image, and
shows every XMP packet as stored."""

from __future__ import annotations

import html

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import (
    QHeaderView,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
)

from gui.sherloq_app.core import xmp_history as X
from gui.sherloq_app.ui.tools import ToolWidget
from gui.sherloq_app.ui.viewer import ImageViewer

COLOURS = {
    X.GENERATED: "#b0b",
    X.COMPOSITE: "#d22",
    X.INCONSISTENT: "#d22",
    X.EDITED: "#d80",
    X.METADATA: "#2a7",
    X.INFO: "#468",
}
SPOT_BGR = {"brush": (255, 160, 0), "gradient": (255, 160, 0), "radial": (255, 160, 0), "mask": (255, 160, 0)}


def spot_view(image: np.ndarray, rep: X.XMPReport) -> np.ndarray:
    """Recorded retouch areas on the image: red for healing and clone spots (with the source in green), blue for local corrections."""
    out = image[..., :3].copy()
    h, w = out.shape[:2]
    lw = max(1, int(round(max(h, w) / 600)))
    for x, y, r, s in rep.to_spots_px(w, h):
        col = SPOT_BGR.get(s.kind, (0, 0, 255))
        cv.circle(out, (x, y), r, col, lw, cv.LINE_AA)
        if s.source is not None:
            sx, sy, _, _ = X.XMPReport(spots=[X.Spot(*s.source, s.radius, s.kind)], crop=rep.crop).to_spots_px(w, h)[0]
            cv.circle(out, (sx, sy), r, (0, 200, 0), lw, cv.LINE_AA)
            cv.arrowedLine(out, (sx, sy), (x, y), (0, 200, 0), lw, cv.LINE_AA, tipLength=0.05)
        cv.putText(out, s.kind, (x + r + 2, y), cv.FONT_HERSHEY_SIMPLEX, 0.4 * lw, col, lw, cv.LINE_AA)
    return out


def findings_html(rep: X.XMPReport) -> str:
    if not rep.packets:
        return "<p><b>No XMP metadata in the file.</b> It was never written or has been removed: absence proves nothing.</p>"
    parts = [f"<p>{len(rep.packets)} XMP packet(s); main packet from {html.escape(rep.main.source)}.</p>"]
    if rep.creator_tool:
        parts.append(f"<p><b>Creator tool:</b> {html.escape(rep.creator_tool)}</p>")
    if rep.dates:
        parts.append("<p>" + "<br>".join(f"{html.escape(k)}: {html.escape(v)}" for k, v in rep.dates.items()) + "</p>")
    if not rep.findings:
        parts.append("<p>Nothing in the packet records edits, sources or generation.</p>")
    for f in sorted(rep.findings, key=lambda f: X.SEVERITY_ORDER.index(f.severity)):
        c = COLOURS.get(f.severity, "#000")
        parts.append(f'<p><b style="color:{c}">[{f.severity}] {html.escape(f.title)}</b><br>{html.escape(f.detail)}</p>')
    if rep.ancestors:
        shown = rep.ancestors[:200]
        parts.append("<p><b>Document ancestors</b><br>" + "<br>".join(html.escape(a) for a in shown)
                     + (f"<br>... {len(rep.ancestors) - 200} more" if len(rep.ancestors) > 200 else "") + "</p>")
    if rep.ingredients:
        parts.append("<p><b>Placed documents</b><br>" + "<br>".join(
            html.escape(", ".join(f"{k}={v}" for k, v in ing.items() if v is not True)) for ing in rep.ingredients) + "</p>")
    if rep.ps_history:
        parts.append("<p><b>Photoshop history log</b><br>" + "<br>".join(html.escape(ln) for ln in rep.ps_history) + "</p>")
    parts.append(
        "<p><i>XMP is written by the software that saved the file. Saves marked /metadata changed only captions, keywords "
        "or ratings; saves marked / or /content wrote the image. Document ancestors are the IDs of files pasted or placed "
        "into this one; compare them with the xmpMM:DocumentID of candidate sources.</i></p>"
    )
    return "".join(parts)


class XMPWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.rep = X.check_file(filename)
        tabs = QTabWidget()
        text = QTextBrowser()
        text.setHtml(findings_html(self.rep))
        tabs.addTab(text, self.tr("Findings"))

        table = QTableWidget(len(self.rep.events), 5)
        table.setHorizontalHeaderLabels(
            [self.tr("When"), self.tr("Action"), self.tr("Software"), self.tr("Changed"), self.tr("Parameters")]
        )
        for i, e in enumerate(self.rep.events):
            for j, v in enumerate((e.when, e.action, e.agent, e.changed, e.parameters)):
                table.setItem(i, j, QTableWidgetItem(v or ""))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        tabs.addTab(table, self.tr("History ({})").format(len(self.rep.events)))

        if self.rep.spots:
            marked = spot_view(image, self.rep)
            tabs.addTab(ImageViewer(image, marked), self.tr("Retouch areas ({})").format(len(self.rep.spots)))

        raw = QPlainTextEdit()
        raw.setReadOnly(True)
        raw.setPlainText(
            "\n\n".join(f"=== {p.source} at byte {p.offset}" + (f" ({p.error})" if p.error else "") + f" ===\n{p.text.strip()}"
                        for p in self.rep.packets) or "No XMP packet."
        )
        tabs.addTab(raw, self.tr("Raw XMP"))
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        sev = self.rep.severity
        self.info_message.emit(f"XMP: {len(self.rep.packets)} packet(s)" + (f", {sev}" if sev else ""))
