"""The Hiding tools: each hides data one way and verifies it with the
matching Sherloq detector."""

from __future__ import annotations

import html
import os

import cv2 as cv
import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
)

from gui.sherloq_app.core import hide as H
from gui.sherloq_app.core import stego_text as ST
from gui.sherloq_app.tools.hiding.base import (
    FilePicker,
    HideWidget,
    Result,
    message_bytes,
)


def _spin(lo, hi, val, suffix=""):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def _combo(items, current=None):
    c = QComboBox()
    c.addItems(items)
    if current:
        c.setCurrentText(current)
    return c


def _channels(cover):
    if cover.ndim == 2:
        return ["Gray"]
    return ["Red", "Green", "Blue", "Alpha"]


class HideCodeWidget(HideWidget):
    title = "Hide QR Code"
    explanation = (
        "Writes a QR code or an EAN-13 barcode into one bit plane of one channel. In bit 0 or 1 it is invisible "
        "in the picture and plain in that bit plane (Hidden Codes finds it). Alpha adds an alpha channel set to "
        "255 and 254: fully opaque to the eye."
    )

    def build(self, form):
        self.kind = _combo(["QR code", "EAN-13 barcode"])
        self.text = QLineEdit("https://example.org/hidden")
        self.channel = _combo(_channels(self.cover), "Red" if self.cover.ndim == 3 else None)
        self.bit = _spin(0, 7, 0)
        self.module = _spin(1, 12, 3, " px")
        self.auto = QCheckBox("in the most textured area")
        self.auto.setChecked(True)
        self.x = _spin(0, 100000, 0, " x")
        self.y = _spin(0, 100000, 0, " y")
        self.invert = QCheckBox("store dark modules as 1")
        form.addRow("Code", self.kind)
        form.addRow("Text or 12 digits", self.text)
        form.addRow("Channel", self.channel)
        form.addRow("Bit plane", self.bit)
        form.addRow("Module size", self.module)
        form.addRow("Position", self.auto)
        form.addRow("", self.x)
        form.addRow("", self.y)
        form.addRow("Inverted", self.invert)

    def make(self):
        if self.kind.currentIndex() == 0:
            mask = H.qr_mask(self.text.text(), self.module.value())
            expected = self.text.text()
        else:
            # OpenCV's 1D reader needs bars of 4 pixels and more on real photos
            mod = max(4, self.module.value())
            mask, expected = H.ean13_mask(self.text.text(), mod, 35 * mod)
        if self.auto.isChecked():
            y, x = H.busiest_position(self.cover, mask.shape)
        else:
            y, x = self.y.value(), self.x.value()
        channel = self.channel.currentText()
        out = H.hide_mask_in_plane(self.cover, mask, channel, self.bit.value(), y, x, self.invert.isChecked())
        return Result(H.png_bytes(out), "png", out, lambda: H.verify_codes(out, expected), f"Code at ({x}, {y}), {mask.shape[1]} x {mask.shape[0]} pixels.")


class HideLsbWidget(HideWidget):
    title = "Hide LSB Message"
    explanation = (
        "Writes a message or a file into the lowest bits in a plain layout, as simple hiding tools do: LSB "
        "Extraction reads it back and LSB Steganalysis estimates its size. LSB matching changes a value by plus "
        "or minus one instead of setting its bit, which defeats the classic LSB attacks."
    )

    def build(self, form):
        self.message = QPlainTextEdit("This message is hidden in the lowest bits of the pixels.")
        self.message.setMaximumHeight(90)
        self.file = FilePicker("Hide a file instead...")
        chans = ["RGB", "BGR", "R", "G", "B"] + (["RGBA"] if self.cover.ndim == 3 and self.cover.shape[2] == 4 else [])
        self.channels = _combo(chans if self.cover.ndim == 3 else ["Y"])
        self.bits = _combo(["b1", "b2", "b1+b2"])
        self.order = _combo(["rows", "columns"])
        self.msb = _combo(["MSB first", "LSB first"])
        self.header = QCheckBox("4 byte length first")
        self.matching = QCheckBox("LSB matching (plus or minus one)")
        form.addRow("Message", self.message)
        form.addRow("File", self.file)
        form.addRow("Channels", self.channels)
        form.addRow("Bit planes", self.bits)
        form.addRow("Order", self.order)
        form.addRow("Bit order", self.msb)
        form.addRow("Header", self.header)
        form.addRow("Method", self.matching)

    def make(self):
        payload = message_bytes(self.message.toPlainText(), self.file.path)
        ch = self.channels.currentText()
        out = H.lsb_write(
            self.cover, payload, ch, self.bits.currentText(), self.order.currentText(), self.msb.currentIndex() == 0,
            self.header.isChecked(), self.matching.isChecked(),
        )
        png = H.png_bytes(out)
        cap = H.lsb_capacity(self.cover, ch, self.bits.currentText())

        def verify():
            ok, text = H.verify_lsb(png, payload)
            return ok, text + "<br>" + H.verify_lsb_estimate(out)

        return Result(png, "png", out, verify, f"{len(payload):,} of {cap:,} bytes ({len(payload) / cap * 100:.1f}% of the layout).")


class HideKeyedWidget(HideWidget):
    title = "Hide with Password"
    explanation = (
        "Scatters the message over pixels chosen by a password, in the lowest bit, by LSB matching. Without the "
        "password no layout reads it; LSB Steganalysis may still sense a long message. Reveal reads a message "
        "back from the loaded image with the password."
    )

    def build(self, form):
        self.message = QPlainTextEdit("Only the password finds this.")
        self.message.setMaximumHeight(90)
        self.file = FilePicker("Hide a file instead...")
        self.password = QLineEdit("correct horse battery staple")
        self.matching = QCheckBox("LSB matching (else replacement)")
        self.matching.setChecked(True)
        self.reveal_button = QPushButton("Reveal from the loaded image")
        self.reveal_button.clicked.connect(self.reveal)
        form.addRow("Message", self.message)
        form.addRow("File", self.file)
        form.addRow("Password", self.password)
        form.addRow("Method", self.matching)
        form.addRow("", self.reveal_button)

    def make(self):
        payload = message_bytes(self.message.toPlainText(), self.file.path)
        if not self.password.text():
            raise ValueError("enter a password")
        out = H.keyed_write(self.cover, payload, self.password.text(), self.matching.isChecked())
        pw = self.password.text()

        def verify():
            back = H.keyed_read(out, pw)
            wrong = H.keyed_read(out, pw + "x")
            text = (
                f"Read back with the password: {len(back or b''):,} bytes; with a wrong password: "
                f"{'nothing' if wrong is None else 'something'}.<br>" + H.verify_lsb_estimate(out)
            )
            return back == payload, text

        return Result(H.png_bytes(out), "png", out, verify, f"{len(payload):,} bytes scattered.")

    def reveal(self):
        data = H.keyed_read(self.cover, self.password.text())
        if data is None:
            self.status.setText("<b>No message for this password</b> in the loaded image.")
            return
        try:
            text = data.decode("utf-8")
            self.status.setText(f"<b>Message found ({len(data):,} bytes):</b><pre>{text[:2000]}</pre>")
        except UnicodeDecodeError:
            self.status.setText(f"<b>Binary message found ({len(data):,} bytes)</b>; saved with Save as.")
            from gui.sherloq_app.tools.stego.common import save_bytes

            save_bytes(self, data, "revealed.bin")


class HideImageWidget(HideWidget):
    title = "Hide Image in Image"
    explanation = (
        "Keeps the top bits of a second image in the lowest bits of this one. With 1 or 2 bits the cover looks "
        "unchanged; the hidden picture shows in the low bit planes (Bit Plane Values) or with Verify."
    )

    def build(self, form):
        self.secret = FilePicker("Choose the image to hide...", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        self.bits = _spin(1, 4, 2, " bits")
        form.addRow("Hidden image", self.secret)
        form.addRow("Low bits used", self.bits)

    def make(self):
        if not self.secret.path:
            raise ValueError("choose the image to hide")
        sec = cv.imread(self.secret.path, cv.IMREAD_COLOR)
        if sec is None:
            raise ValueError("cannot read that image")
        k = self.bits.value()
        out = H.image_in_image(self.cover, sec, k)

        def verify():
            rev = H.reveal_image(out, k)
            low = np.uint8((1 << k) - 1)
            expected = H.image_in_image(np.zeros_like(self.cover), sec, k) & low
            share = float(np.mean((out & low) == expected))
            self.revealed = rev
            return share == 1.0, (
                f"The lowest {k} bits hold the top {k} bits of the hidden image in {share:.1%} of the values; "
                "the viewer shows them stretched."
            )

        return Result(H.png_bytes(out), "png", out, verify)

    def verified(self, res):
        super().verified(res)
        if getattr(self, "revealed", None) is not None:
            from gui.sherloq_app.tools.hiding.base import bgr

            self.viewer.update_processed(bgr(self.revealed))


class HideFaintWidget(HideWidget):
    title = "Faint Overlay"
    explanation = (
        "Adds text or a QR code at one to a few levels of brightness. Invisible at a glance, it shows when the "
        "contrast is stretched (Hidden Content). A QR code goes in the flattest areas that are not clipped, "
        "trying each until Hidden Codes' contrast view decodes it; texture and noise defeat weak codes."
    )

    def build(self, form):
        self.kind = _combo(["Text", "QR code"])
        self.text = QPlainTextEdit("CONFIDENTIAL")
        self.text.setMaximumHeight(70)
        self.amp = _spin(1, 8, 2, " levels")
        self.module = _spin(2, 20, 3, " px (QR)")
        form.addRow("Mark", self.kind)
        form.addRow("Text", self.text)
        form.addRow("Strength", self.amp)
        form.addRow("Module size", self.module)

    def make(self):
        text = self.text.toPlainText()
        if self.kind.currentIndex() == 0:
            mask = H.text_mask(text, self.cover.shape[:2])
            out = H.faint_overlay(self.cover, mask, self.amp.value(), 0, 0)
            return Result(
                H.png_bytes(out), "png", out, None, "Stretch the contrast (Hidden Content, Enhancing Magnifier) to see it."
            )
        out, (y, x), decoded = H.faint_qr(self.cover, text, self.module.value(), self.amp.value())
        note = (
            f"QR code at ({x}, {y}), the first flat area where the contrast view decodes it."
            if decoded
            else f"QR code at ({x}, {y}); no flat area let the contrast view decode it at this strength: raise it."
        )
        return Result(H.png_bytes(out), "png", out, lambda: H.verify_codes(out, text), note)


SCHEMES = [
    "Unicode tag characters",
    "Emoji variation selectors",
    "Zero width binary",
    "StegCloak (not encrypted)",
    "SNOW trailing whitespace",
    "Homoglyphs",
]


class HideTextWidget(HideWidget):
    title = "Hide in Text Field"
    explanation = (
        "Hides a message inside the text of a metadata field, so the field reads normally. The pixels are not "
        "touched: PNG files get an iTXt chunk, JPEG files a comment segment (other formats become PNG). Text "
        "Steganography reads it back."
    )

    def build(self, form):
        self.scheme = _combo(SCHEMES)
        self.key = QLineEdit("Description")
        self.cover_text = QPlainTextEdit(
            "Morning light over the harbour, taken from the old pier while the boats were heading out to sea."
        )
        self.cover_text.setMaximumHeight(80)
        self.message = QLineEdit("meet at the north gate")
        form.addRow("Scheme", self.scheme)
        form.addRow("Field name (PNG)", self.key)
        form.addRow("Visible text", self.cover_text)
        form.addRow("Hidden message", self.message)

    def make(self):
        cover, msg = self.cover_text.toPlainText(), self.message.text()
        if not msg:
            raise ValueError("enter a message")
        i = self.scheme.currentIndex()
        if i == 0:
            text = ST.encode_tags(cover, msg)
        elif i == 1:
            text = ST.encode_selectors(cover, msg.encode("utf-8"))
        elif i == 2:
            text = ST.encode_zero_width(cover, msg.encode("utf-8"))
        elif i == 3:
            text = ST.encode_stegcloak(cover, msg)
        elif i == 4:
            text = ST.encode_snow(cover, msg.encode("utf-8"))
        else:
            text = ST.encode_homoglyphs(cover, msg.encode("utf-8"))
        data, ext = H.add_text_field(self.source_bytes(), self.key.text() or "Description", text)
        return Result(data, ext, None, lambda: H.verify_text(data, msg), f"Field text: {ST.visible(text, 300)}")


class HideAppendWidget(HideWidget):
    title = "Append Hidden File"
    explanation = (
        "Adds a file after the end of the image data. Viewers ignore it; as a ZIP archive, unzip tools open it "
        "straight from the image. Hidden Data finds it."
    )

    def build(self, form):
        self.message = QPlainTextEdit("Appended text after the image.")
        self.message.setMaximumHeight(80)
        self.file = FilePicker("Append a file instead...")
        self.zip = QCheckBox("as a ZIP archive")
        self.zip.setChecked(True)
        form.addRow("Text", self.message)
        form.addRow("File", self.file)
        form.addRow("Format", self.zip)

    def make(self):
        payload = message_bytes(self.message.toPlainText(), self.file.path)
        name = os.path.basename(self.file.path) if self.file.path else "hidden.txt"
        src = self.source_bytes()
        data = H.append_payload(src, payload, name, self.zip.isChecked())
        ext = os.path.splitext(self.filename or "x.png")[1].lstrip(".").lower() or "png"
        return Result(data, ext, None, lambda: H.verify_file(data), f"{len(data) - len(src):,} bytes appended.")


class HideClassicWidget(HideWidget):
    title = "Classic Embedders"
    explanation = (
        "Published methods, written as the Sherloq analysers expect: pixel value differencing (Wu and Tsai), BPCS "
        "(Kawaguchi and Eason), stealth pnginfo (the alpha channel copy of a diffusion recipe) and the dwtDct "
        "invisible watermark of Stable Diffusion tools (Verify reads each one back)."
    )

    def build(self, form):
        self.method = _combo(["PVD (green channel)", "BPCS (green channel, Gray code)", "Stealth pnginfo (alpha)", "dwtDct watermark"])
        self.message = QPlainTextEdit("Hidden with a classic method.")
        self.message.setMaximumHeight(80)
        form.addRow("Method", self.method)
        form.addRow("Message", self.message)

    def make(self):
        from gui.sherloq_app.core import (
            gen_metadata,
            invisible_wm,
            stego_bpcs,
            stego_pvd,
        )

        msg = self.message.toPlainText()
        if not msg:
            raise ValueError("enter a message")
        data = msg.encode("utf-8")
        base = self.cover[:, :, :3] if self.cover.ndim == 3 else cv.cvtColor(self.cover, cv.COLOR_GRAY2BGR)
        i = self.method.currentIndex()
        if i == 0:
            out = stego_pvd.embed(base, data, "G")
            verify = lambda: (msg in self._pvd(out), stego_pvd.analyse(out).summary())
        elif i == 1:
            out = base.copy()
            out[:, :, 1] = stego_bpcs.embed(base[:, :, 1], data)
            verify = lambda: (msg in self._bpcs(out), stego_bpcs.analyse(out).summary())
        elif i == 2:
            rgba = gen_metadata.embed_stealth(cv.cvtColor(base, cv.COLOR_BGR2RGB), msg, "alpha", True)
            out = cv.cvtColor(rgba, cv.COLOR_RGBA2BGRA)
            verify = lambda: self._stealth(rgba, msg)
        else:
            bits = np.unpackbits(np.frombuffer(data[:32], np.uint8))
            out = invisible_wm.embed(base, bits)
            verify = lambda: self._wm(out, bits)
        return Result(H.png_bytes(out), "png", out, verify)

    @staticmethod
    def _pvd(out):
        from gui.sherloq_app.core import stego_pvd

        r = stego_pvd.analyse(out)
        return r.stream.decode("utf-8", "replace")

    @staticmethod
    def _bpcs(out):
        from gui.sherloq_app.core import stego_bpcs

        r = stego_bpcs.analyse(out)
        return r.stream.decode("utf-8", "replace")

    @staticmethod
    def _stealth(rgba, msg):
        from gui.sherloq_app.core import gen_metadata

        got = gen_metadata.stealth_read(rgba)
        return (got is not None and got[1] == msg), f"Stealth pnginfo reads: {got[0] + ': ' + got[1][:200] if got else 'nothing'}"

    @staticmethod
    def _wm(out, bits):
        from gui.sherloq_app.core import invisible_wm as W

        # ASCII text repeats with a period of 8 bits, which the blind length
        # search can take for the message: the read is checked at the known length
        votes = W.block_votes(out)
        got, _ = W.read_bits(votes, len(bits))
        z = W.match_z(votes, bits)
        wrong = int(np.sum(got != bits))
        ok = z >= W.MATCH_Z and wrong == 0
        text = np.packbits(got).tobytes().decode("latin-1")
        return ok, (
            f"Invisible Watermark read at {len(bits)} bits: {wrong} wrong, match z {z:.1f}, text {html.escape(repr(text))}. "
            "The tool's blind search may report another period: ASCII text repeats every 8 bits."
        )


class HideJpegWidget(HideWidget):
    title = "Hide in JPEG Coefficients"
    explanation = (
        "Hides a message in the quantized DCT coefficients and writes a JPEG, the way JSteg (LSB of every "
        "coefficient but 0 and 1, from the first block on), F5 (password order, matrix encoding, magnitudes only "
        "lowered) and OutGuess (password order, then the histogram restored) do. A JPEG cover keeps its own "
        "coefficients; other images are compressed first. JPEG Steganalysis attacks all three."
    )

    def build(self, form):
        from gui.sherloq_app.core import hide_jpeg as HJ

        self.method = _combo(list(HJ.METHODS), "F5")
        self.message = QPlainTextEdit("This message lives in the DCT coefficients.")
        self.message.setMaximumHeight(90)
        self.file = FilePicker("Hide a file instead...")
        self.password = QLineEdit("correct horse battery staple")
        self.quality = _spin(50, 98, 90, " (non JPEG covers)")
        self.capacity = QLabel("")
        self.capacity.setWordWrap(True)
        form.addRow("Method", self.method)
        form.addRow("Message", self.message)
        form.addRow("File", self.file)
        form.addRow("Password", self.password)
        form.addRow("Quality", self.quality)
        form.addRow("Capacity", self.capacity)
        self.method.currentIndexChanged.connect(self.show_capacity)
        self.quality.valueChanged.connect(self.show_capacity)
        self._jpeg = None
        self.show_capacity()

    def _cover_jpeg(self):
        from gui.sherloq_app.core import jpeg_codec as J

        key = self.quality.value()
        if self._jpeg is None or (self._jpeg[2] and self._jpeg[3] != key):
            data = self.source_bytes() if self.filename else None
            j, note = J.load_cover(data, self.cover[:, :, :3] if self.cover.ndim == 3 else self.cover, key)
            self._jpeg = (J.write(j), note, "compressed" in note or "pixels" in note, key)
        return self._jpeg

    def show_capacity(self):
        from gui.sherloq_app.core import hide_jpeg as HJ
        from gui.sherloq_app.core import jpeg_codec as J

        try:
            data, note, _, _ = self._cover_jpeg()
            cap = HJ.capacity(J.read(data), self.method.currentText())
            self.capacity.setText(f"about {cap:,} bytes with {self.method.currentText()}; cover: {note}.")
        except Exception as e:  # noqa: BLE001
            self.capacity.setText(f"no capacity: {e}")

    def make(self):
        from gui.sherloq_app.core import hide_jpeg as HJ
        from gui.sherloq_app.core import jpeg_codec as J

        payload = message_bytes(self.message.toPlainText(), self.file.path)
        method = self.method.currentText()
        pw = self.password.text()
        if method != "JSteg" and not pw:
            raise ValueError("enter a password")
        cover_data, note, _, _ = self._cover_jpeg()
        j = J.read(cover_data)
        what = HJ.embed(j, method, payload, pw)
        data = J.write(j)
        out = J.decode(data)

        def verify():
            back = HJ.extract(J.read(data), method, pw)
            return back == payload, f"Read back: {len(back or b''):,} bytes.<br>" + _jpeg_detector(data, method)

        return Result(data, "jpg", out, verify, f"{what} Cover: {note}.")


def _jpeg_detector(data: bytes, method: str) -> str:
    """JPEG Steganalysis on the written file, and whether it flags the method."""
    import tempfile

    from gui.sherloq_app.core import stego_jpeg as SJ
    from gui.sherloq_app.core.jpeg import file_tables

    fd, path = tempfile.mkstemp(suffix=".jpg")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        tables = file_tables(path)
        exact = SJ.file_coefficients(path)
        r = SJ.analyse(cv.imread(path), tables[0], "the file's own table.", SJ.file_luma(path), exact[0] if exact else None)
    finally:
        os.remove(path)
    flagged = {
        "JSteg": r.jsteg_extent >= 0.05,
        "F5": r.beta >= SJ.BETA_FLAG,
        "OutGuess": r.og_measurable and r.og_score >= SJ.OG_FLAG,
    }[method]
    head = (
        f"<b>JPEG Steganalysis flags the {method} embedding.</b>"
        if flagged
        else f"<b>JPEG Steganalysis does not flag the {method} embedding</b> (short messages, and F5 with matrix "
        "encoding, change too few coefficients)."
    )
    return head + "<br>" + r.summary()


class HidePaletteWidget(HideWidget):
    title = "Hide in Palette"
    explanation = (
        "EzStego: the palette is sorted so neighbours look alike, and each pixel's position in that order gets a "
        "message bit in its lowest bit, so a pixel only ever moves to the neighbouring colour. Writes an 8 bit "
        "PNG; true colour images are reduced to a palette first. Without a password the bits run from the first "
        "pixel on, as EzStego does. Palette Steganalysis tests the same orders (its colour path approximates "
        "EzStego's own sort)."
    )

    def build(self, form):
        self.order = _combo(["colour path", "luminance"])
        self.message = QPlainTextEdit("Hidden in the order of the palette.")
        self.message.setMaximumHeight(90)
        self.file = FilePicker("Hide a file instead...")
        self.password = QLineEdit("")
        self.password.setPlaceholderText("empty: sequential, as EzStego")
        self.colors = _spin(16, 256, 256, " colours")
        form.addRow("Sorted by", self.order)
        form.addRow("Message", self.message)
        form.addRow("File", self.file)
        form.addRow("Password", self.password)
        form.addRow("Palette size", self.colors)

    def make(self):
        payload = message_bytes(self.message.toPlainText(), self.file.path)
        idx, pal = H.to_palette(self.cover[:, :, :3] if self.cover.ndim == 3 else self.cover, self.colors.value())
        order, pw = self.order.currentText(), self.password.text()
        out_idx = H.palette_embed(idx, pal, payload, order, pw)
        png = H.palette_png(out_idx, pal)
        out = cv.cvtColor(pal[out_idx].astype(np.uint8), cv.COLOR_RGB2BGR)
        changed = int(np.count_nonzero(out_idx != idx))

        def verify():
            import io

            from PIL import Image

            with Image.open(io.BytesIO(png)) as im:
                back_idx = np.asarray(im).astype(np.int64)
                back_pal = np.asarray(im.getpalette(), np.uint8).reshape(-1, 3)[: len(pal)]
            back = H.palette_extract(back_idx, back_pal, order, pw)
            flagged, text = H.verify_palette(png, order)
            head = (
                f"<b>Palette Steganalysis flags the {order} order.</b>"
                if flagged
                else f"<b>Palette Steganalysis does not flag the {order} order</b> (too short a message)."
            )
            return back == payload, f"Read back: {len(back or b''):,} bytes.<br>{head}<br>{text}"

        return Result(png, "png", out, verify, f"{len(pal)} colours; {changed:,} pixels moved to the neighbouring colour.")


class HideDotsWidget(HideWidget):
    title = "Print Tracking Dots"
    explanation = (
        "Prints the Xerox DocuColor tracking code over the page as faint yellow dots on a 1 mm lattice, repeated "
        "across the page as a colour laser printer does: date, time and serial number in a 15 x 8 grid with odd "
        "parity (the layout the EFF decoded). Use it on a scan or document image; Printer Tracking Dots reads it "
        "back. Saved as PNG: JPEG chroma subsampling smears dots this small."
    )

    def build(self, form):
        from PySide6.QtCore import QDateTime
        from PySide6.QtWidgets import QDateTimeEdit

        self.when = QDateTimeEdit(QDateTime.currentDateTime())
        self.when.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.serial = QLineEdit("21052857")
        self.dpi = _spin(150, 1200, 600, " dpi")
        self.strength = _spin(5, 120, 30, " levels of blue")
        form.addRow("Printed", self.when)
        form.addRow("Serial (6 or 8 digits)", self.serial)
        form.addRow("Page resolution", self.dpi)
        form.addRow("Dot strength", self.strength)

    def make(self):
        dt = self.when.dateTime()
        d, t = dt.date(), dt.time()
        serial = "".join(ch for ch in self.serial.text() if ch.isdigit())
        grid = H.docucolor_grid(t.minute(), t.hour(), d.day(), d.month(), d.year(), serial)
        dpi = self.dpi.value()
        rgb = self.cover if self.cover.ndim == 2 else self.cover[:, :, 1:3].min(axis=2)
        if np.mean(rgb > 150) < 0.2:
            raise ValueError("the image has little light paper area: the dots go on paper, use a scan of a page")
        out = H.tracking_dots(self.cover, grid, dpi, strength=self.strength.value())
        expected = (t.minute(), t.hour(), d.day(), d.month(), d.year(), serial[2:] if serial[:2] == "00" and len(serial) == 8 else serial)
        return Result(
            H.png_bytes(out), "png", out, lambda: H.verify_dots(out, dpi, expected), "Dots only fall on paper (light) areas."
        )


class HideAdaptiveWidget(HideWidget):
    title = "Adaptive Hiding (STC)"
    explanation = (
        "Modern content adaptive steganography: every pixel gets a cost (HILL: cheap in noisy texture, dear in "
        "smooth areas) and a syndrome trellis code finds the cheapest plus or minus one changes that carry the "
        "message, often several bits per change. Only the password reads it back. Sherloq has no detector for "
        "this: LSB Steganalysis targets LSB replacement. Show the changes amplified to see where it writes."
    )

    def build(self, form):
        from gui.sherloq_app.core import hide_adaptive as A

        self.message = QPlainTextEdit("Written where the picture is busiest.")
        self.message.setMaximumHeight(90)
        self.file = FilePicker("Hide a file instead...")
        self.password = QLineEdit("correct horse battery staple")
        cap = QLabel(f"about {A.capacity(self.cover):,} bytes (half a bit per pixel and channel used, at most "
                     f"{A.MAX_ELEMENTS:,} values); short messages are far harder to find")
        cap.setWordWrap(True)
        form.addRow("Message", self.message)
        form.addRow("File", self.file)
        form.addRow("Password", self.password)
        form.addRow("Capacity", cap)

    def make(self):
        from gui.sherloq_app.core import hide_adaptive as A

        payload = message_bytes(self.message.toPlainText(), self.file.path)
        pw = self.password.text()
        if not pw:
            raise ValueError("enter a password")
        base = self.cover[:, :, :3] if self.cover.ndim == 3 and self.cover.shape[2] == 4 else self.cover
        out, changed, rate = A.embed(base, payload, pw)
        if self.cover.ndim == 3 and self.cover.shape[2] == 4:
            out = np.dstack([out, self.cover[:, :, 3]])

        def verify():
            back = A.extract(out[:, :, :3] if out.ndim == 3 and out.shape[2] == 4 else out, pw)
            return back == payload, (
                f"Read back with the password: {len(back or b''):,} bytes.<br><b>LSB Steganalysis</b> (made for LSB "
                "replacement, blind to plus or minus one changes):<br>" + H.verify_lsb_estimate(out)
            )

        bits = 8 * len(payload)
        return Result(
            H.png_bytes(out), "png", out, verify,
            f"{changed:,} values changed for {bits:,} bits ({bits / max(changed, 1):.1f} bits per change), "
            f"{rate:.3f} bits per used value.",
        )
