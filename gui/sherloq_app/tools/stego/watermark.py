"""Invisible Watermark: the DWT DCT mark Stable Diffusion tools put in their output.

Reads the block votes of the invisible-watermark package's dwtDct method,
scores every message length, matches the known generator messages (also in
cropped images) and shows the vote map, the length scores, the bits as read
and the quantization residue of each 8 pixel grid offset."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout

from gui.sherloq_app.core import invisible_wm as WM
from gui.sherloq_app.tools.stego.common import Worker
from gui.sherloq_app.ui.tools import ToolWidget, keep_alive
from gui.sherloq_app.ui.viewer import ImageViewer


def vote_view(image: np.ndarray, res: WM.WatermarkCheck) -> np.ndarray:
    """Each 8 x 8 pixel block coloured by its vote: does it agree with the bit it carries?"""
    oy, ox = res.residue_offset if res.cropped is not None else (0, 0)
    g = WM.block_votes(WM.u_plane(image)[oy:, ox:], grid=True)
    h, w = image.shape[:2]
    out = cv.cvtColor(cv.cvtColor(image[..., :3], cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR) // 2
    H, W = g.shape
    if res.bits is not None and res.cropped is None:
        want = res.bits[np.arange(H * W) % len(res.bits)].reshape(H, W)
        agree = g == want
        col = np.where(agree[..., None], np.array([0, 200, 0], np.uint8), np.array([0, 0, 220], np.uint8))
    else:
        col = np.where(g[..., None] > 0, np.array([230, 230, 230], np.uint8), np.array([40, 40, 40], np.uint8))
    big = np.repeat(np.repeat(col, 8, 0), 8, 1)
    ys, xs = min(big.shape[0], h - oy), min(big.shape[1], w - ox)
    out[oy : oy + ys, ox : ox + xs] = (0.5 * out[oy : oy + ys, ox : ox + xs] + 0.5 * big[:ys, :xs]).astype(np.uint8)
    return out


def score_plot(res: WM.WatermarkCheck, size=(360, 900)) -> np.ndarray:
    """Mean |z| of the bits for every message length, with the threshold and the chosen length."""
    h, w = size
    out = np.full((h, w, 3), 255, np.uint8)
    if not res.scores:
        return out
    Ls = np.array(sorted(res.scores))
    s = np.array([res.scores[L] for L in Ls])
    top = max(float(s.max()), WM.FOUND_Z) * 1.1
    m = 40

    def px(L, v):
        return int(m + (L - Ls[0]) / (Ls[-1] - Ls[0]) * (w - 2 * m)), int(h - m - v / top * (h - 2 * m))

    cv.line(out, px(Ls[0], WM.FOUND_Z), px(Ls[-1], WM.FOUND_Z), (0, 0, 220), 1)
    pts = np.array([px(L, v) for L, v in zip(Ls, s)], np.int32)
    cv.polylines(out, [pts], False, (120, 60, 0), 1, cv.LINE_AA)
    for L in (48, 136):
        cv.line(out, px(L, 0), px(L, top), (200, 200, 200), 1)
        cv.putText(out, str(L), (px(L, 0)[0] - 10, h - m + 15), cv.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv.LINE_AA)
    if res.length is not None and res.length in res.scores:
        cv.circle(out, px(res.length, res.scores[res.length]), 5, (0, 160, 0), -1)
    cv.line(out, (m, h - m), (w - m, h - m), (0, 0, 0), 1)
    cv.line(out, (m, m), (m, h - m), (0, 0, 0), 1)
    cv.putText(out, f"message length {Ls[0]}..{Ls[-1]} bits", (w // 2 - 80, h - 8), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv.LINE_AA)
    cv.putText(out, f"mean |z| (red: {WM.FOUND_Z:g})", (m, m - 12), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv.LINE_AA)
    return out


def bits_view(res: WM.WatermarkCheck, cell: int = 18) -> np.ndarray:
    """The bits as read (dark: 1) with each bit's distance from the split, and the known message under it."""
    if res.bits is None:
        out = np.full((cell * 4, cell * 16, 3), 255, np.uint8)
        cv.putText(out, "no message read", (10, cell * 2), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv.LINE_AA)
        return out
    L = len(res.bits)
    per = 32 if L > 32 else L
    rows = (L + per - 1) // per
    ref = None
    m = res.match
    if m is not None:
        ref = np.asarray(WM.KNOWN[m[0]])
    out = np.full((rows * cell * 3 + cell, per * cell + 2 * cell, 3), 255, np.uint8)
    conf = res.agreement / max(float(res.agreement.max()), 1e-9) if res.agreement is not None else np.ones(L)
    for k in range(L):
        r, c = divmod(k, per)
        x, y = cell + c * cell, cell // 2 + r * cell * 3
        v = int(res.bits[k])
        shade = int(255 - 200 * conf[k])
        colour = (shade // 3, shade // 3, shade // 3) if v else (255, 255, 255)
        cv.rectangle(out, (x, y), (x + cell - 2, y + cell - 2), colour, -1)
        cv.rectangle(out, (x, y), (x + cell - 2, y + cell - 2), (120, 120, 120), 1)
        if ref is not None:
            ok = ref[k] == v
            cv.rectangle(out, (x, y + cell), (x + cell - 2, y + 2 * cell - 2), (40, 40, 40) if ref[k] else (255, 255, 255), -1)
            cv.rectangle(out, (x, y + cell), (x + cell - 2, y + 2 * cell - 2), (0, 160, 0) if ok else (0, 0, 220), 1)
    return out


def residue_view(res: WM.WatermarkCheck, cell: int = 48) -> np.ndarray:
    """8 x 8 grid offsets: share of blocks whose largest value sits on a quantization level."""
    out = np.full((8 * cell + cell, 8 * cell + cell, 3), 255, np.uint8)
    g = res.residue
    if g is None:
        return out
    lo, hi = float(g.min()), max(float(g.max()), float(g.min()) + 1e-6)
    for y in range(8):
        for x in range(8):
            t = (g[y, x] - lo) / (hi - lo)
            c = (int(255 * (1 - t)), int(255 * (1 - t) + 120 * t), 255)
            p0 = (cell + x * cell, cell + y * cell)
            cv.rectangle(out, p0, (p0[0] + cell - 2, p0[1] + cell - 2), c, -1)
            cv.putText(out, f"{g[y, x]:.2f}", (p0[0] + 4, p0[1] + cell // 2 + 4), cv.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv.LINE_AA)
        cv.putText(out, str(y), (cell // 2 - 4, cell + y * cell + cell // 2 + 4), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv.LINE_AA)
        cv.putText(out, str(y), (cell + y * cell + cell // 2 - 4, cell // 2 + 4), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv.LINE_AA)
    return out


class InvisibleWatermarkWidget(ToolWidget):
    def __init__(self, filename, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.result = None
        self.view_combo = QComboBox()
        self.view_combo.addItems(
            [self.tr("Block votes"), self.tr("Message length scores"), self.tr("Bits as read"), self.tr("Grid residue")]
        )
        self.summary = QLabel(self.tr("Reading the watermark blocks..."))
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.viewer = ImageViewer(image, image)
        top = QHBoxLayout()
        top.addWidget(QLabel(self.tr("View:")))
        top.addWidget(self.view_combo)
        top.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.viewer, 1)
        layout.addWidget(self.summary)
        self.view_combo.currentIndexChanged.connect(self.show_view)
        self.worker = Worker(WM.analyse, image)
        self.worker.result_ready.connect(self.finished)
        self.worker.error.connect(lambda m: self.summary.setText(f"<b>Error:</b> {m}"))
        keep_alive(self.worker)
        self.worker.start()

    def finished(self, res):
        self.result = res
        self.summary.setText(
            res.summary()
            + "<br><i>Block votes: each 8 x 8 pixel block reads one bit from the U channel's wavelet band "
            "(green: agrees with the bit read for its position, red: disagrees; gray when no message was read). "
            "Grid residue: share of blocks whose largest value sits on the mark's quantization levels, per grid offset; "
            "a marked, losslessly saved image stands out on one offset.</i>"
        )
        self.show_view()
        self.info_message.emit("Invisible watermark check done")

    def show_view(self):
        res = self.result
        if res is None:
            return
        v = self.view_combo.currentIndex()
        if v == 0:
            img = vote_view(self.image, res) if res.blocks else self.image
        elif v == 1:
            img = score_plot(res)
        elif v == 2:
            img = bits_view(res)
        else:
            img = residue_view(res)
        self.viewer.update_original(self.image if v == 0 else img)
        self.viewer.update_processed(img)
