"""Data hidden in an image file's container rather than in its pixels.

An image file is a sequence of tagged blocks (JPEG segments, PNG chunks, GIF
blocks, RIFF chunks) that decoders walk and then stop. Anything a decoder
skips is invisible on screen yet travels with the file:

* data after the end marker (JPEG EOI, PNG IEND, GIF trailer, RIFF size,
  BMP size): the classic "copy /b image.jpg + archive.zip" hiding;
* files embedded inside or after the structure, found by their signatures,
  and files that are at once an image and a ZIP archive (polyglots);
* unknown or private segments and chunks, comments and text chunks, and
  bytes between segments that no decoder reads;
* PNG specifics: chunk checksums that no longer match, data after the end of
  the compressed stream, rows beyond the declared height (the image is taller
  than the header says), invalid row filter bytes, and messages spelled by
  the sequence of row filter types (each row's filter is the encoder's free
  choice and leaves the pixels unchanged);
* BMP specifics: a gap between the headers and the pixels, nonzero row
  padding.

Phones legitimately append extra images (MPF depth maps, HDR gain maps, motion
photo videos); those are named as such.
"""

from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass, field

from gui.sherloq_app.core.signatures import entropy, file_end, identify, looks_like_text, printable_run, scan

INFO, NOTE, ALERT = 0, 1, 2
LEVEL = {INFO: "info", NOTE: "notable", ALERT: "suspicious"}


@dataclass
class Finding:
    level: int
    title: str
    detail: str = ""
    offset: int | None = None
    length: int = 0  # bytes that can be carved (0 = nothing to save)
    ext: str = "bin"


@dataclass
class TextItem:
    where: str
    key: str
    text: str


@dataclass
class FileReport:
    format: str
    size: int
    end: int | None  # where the image structure ends
    structure: list[str] = field(default_factory=list)  # one line per block
    findings: list[Finding] = field(default_factory=list)
    texts: list[TextItem] = field(default_factory=list)
    extra_rows: int = 0  # PNG rows beyond the declared height

    def add(self, *a, **k):
        self.findings.append(Finding(*a, **k))

    @property
    def worst(self) -> int:
        return max((f.level for f in self.findings), default=INFO)

    def summary(self) -> str:
        alerts = [f for f in self.findings if f.level == ALERT]
        notes = [f for f in self.findings if f.level == NOTE]
        if alerts:
            head = f"<b>{len(alerts)} suspicious finding(s)</b> in the {self.format} container"
        elif notes:
            head = f"<b>Nothing clearly hidden</b>, {len(notes)} notable item(s) in the {self.format} container"
        else:
            head = f"<b>Nothing hidden found</b> in the {self.format} container"
        end = f"; the image structure ends at byte {self.end:,} of {self.size:,}" if self.end is not None else ""
        return head + end + "."


def _printable(b: bytes) -> bool:
    """Plain text (ASCII or UTF-8 without control characters)."""
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        t = b.decode("latin-1")
    return all(c.isprintable() or c in "\t\r\n" for c in t)


def _hexdump(b: bytes, n: int = 48) -> str:
    return b[:n].hex(" ")


def _describe_bytes(b: bytes) -> str:
    """What a run of unexplained bytes looks like."""
    if not b:
        return "empty"
    if b.count(0) == len(b):
        return "all zero bytes (padding)"
    sig = identify(b)
    if sig:
        return f"starts with a {sig.name}"
    if looks_like_text(b):
        return f"text: {b[: min(printable_run(b), 120)].decode('ascii', 'replace')!r}"
    e = entropy(b[:65536])
    kind = "random looking: encrypted or compressed" if e > 7.5 else "structured binary"
    return f"{kind} (entropy {e:.2f} bits per byte), starts {_hexdump(b, 16)}"


def _appended(report: FileReport, data: bytes, start: int, phone_images: bool = False) -> None:
    """Explain everything from ``start`` to the end of the file."""
    pos = start
    n = len(data)
    while pos < n:
        rest = data[pos:]
        if rest.count(0) == len(rest):
            report.add(INFO, f"{len(rest):,} zero bytes of padding at the end", offset=pos)
            return
        sig = identify(data, pos)
        if sig is not None:
            end = file_end(data, pos, sig)
            if sig.ext == "jpg":
                end = jpeg_end(data, pos) or end
            end = min(end, n) if end else n
            if sig.ext == "jpg" and phone_images:
                report.add(INFO, f"Appended JPEG image of {end - pos:,} bytes",
                           "Listed in the MPF index: phones store depth maps, gain maps and previews this way.",
                           pos, end - pos, sig.ext)
            else:
                report.add(ALERT, f"{sig.name} appended after the image ({end - pos:,} bytes)",
                           "Decoders stop at the end marker; this file rides along unseen.", pos, end - pos, sig.ext)
            pos = end
            continue
        if rest.startswith(b"AXS!") or rest.endswith(b"AXS!"):
            report.add(NOTE, f"AFCP trailer ({len(rest):,} bytes)", "AXS File Concatenation Protocol: IPTC data some programs append.", pos, len(rest))
            return
        if rest.endswith(b"SEFT"):
            report.add(NOTE, f"Samsung trailer ({len(rest):,} bytes)", "Samsung phones append edit history, depth or motion data in a SEFH/SEFT trailer.", pos, len(rest))
            return
        if rest[4:8] == b"ftyp":
            report.add(NOTE, f"Video appended after the image ({len(rest):,} bytes)",
                       "Motion photos (Google, Samsung) append an MP4 clip this way.", pos, len(rest), "mp4")
            return
        report.add(ALERT, f"{len(rest):,} bytes after the end of the image", _describe_bytes(rest), pos, len(rest))
        return


# JPEG ------------------------------------------------------------------------------

_APP_KNOWN = {
    0: (b"JFIF\0", b"JFXX\0", b"AVI1", b"Ocad"),
    1: (b"Exif\0", b"http://ns.adobe.com/xap/1.0/\0", b"http://ns.adobe.com/xmp/extension/\0", b"XMP\0"),
    2: (b"ICC_PROFILE\0", b"MPF\0", b"FPXR\0", b"urn:iso:std:iso:ts:21496:-1\0"),
    3: (b"META", b"Meta"),
    11: (b"JP",),  # JPEG XT / HDR
    12: (b"Ducky", b"PictureInfo"),
    13: (b"Photoshop 3.0\0", b"Adobe_CM"),
    14: (b"Adobe",),
}


def jpeg_end(data: bytes, pos: int = 0) -> int | None:
    """End of the JPEG that starts at ``pos`` (after its EOI), walking segments
    and entropy coded data so embedded thumbnails do not end it early."""
    n = len(data)
    if data[pos : pos + 2] != b"\xff\xd8":
        return None
    p = pos + 2
    while p + 2 <= n:  # an EOI in the last two bytes still ends it
        if data[p] != 0xFF:
            q = data.find(b"\xff", p)
            if q < 0:
                return None
            p = q
            continue
        m = data[p + 1]
        if m == 0xFF:
            p += 1
            continue
        if m == 0xD9:
            return p + 2
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            p += 2
            continue
        if p + 4 > n:
            return None
        length = struct.unpack(">H", data[p + 2 : p + 4])[0]
        p += 2 + length
        if m == 0xDA:
            p = _scan_end(data, p)
    return None


def _scan_end(data: bytes, p: int) -> int:
    """First marker after entropy coded data starting at ``p``."""
    n = len(data)
    while True:
        q = data.find(b"\xff", p)
        if q < 0 or q + 1 >= n:
            return n
        m = data[q + 1]
        if m == 0x00 or 0xD0 <= m <= 0xD7 or m == 0xFF:
            p = q + 1 if m == 0xFF else q + 2
            continue
        return q


def _jpeg(report: FileReport, data: bytes) -> None:
    n = len(data)
    p = 2
    phone = False
    regions = []  # (start, end, label) of segments, for embedded signatures
    while p < n:
        if data[p] != 0xFF:
            q = data.find(b"\xff", p)
            q = n if q < 0 else q
            report.add(ALERT, f"{q - p:,} bytes between segments", "No decoder reads them. " + _describe_bytes(data[p:q]), p, q - p)
            p = q
            continue
        m = data[p + 1] if p + 1 < n else 0
        if m == 0xFF:
            p += 1
            continue
        if m == 0xD9:
            report.end = p + 2
            report.structure.append(f"{p:>10,}  EOI")
            break
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            p += 2
            continue
        if p + 4 > n:
            report.add(NOTE, "File truncated inside a segment header", offset=p)
            break
        length = struct.unpack(">H", data[p + 2 : p + 4])[0]
        body = data[p + 4 : p + 2 + length]
        name = _marker_name(m)
        report.structure.append(f"{p:>10,}  {name:<6} {length:>7,} bytes  {_ident(body) if 0xE0 <= m <= 0xEF else ''}")
        if 0xE0 <= m <= 0xEF:
            k = m - 0xE0
            if body.startswith(b"MPF\0"):
                phone = True
            if not any(body.startswith(x) for x in _APP_KNOWN.get(k, ())) and identify(body) is None:
                report.add(NOTE, f"Unknown APP{k} segment ({length - 2:,} bytes)", _describe_bytes(body), p + 4, len(body))
            regions.append((p + 4, p + 2 + length, f"APP{k} {_ident(body)}".strip()))
        elif m == 0xFE:
            text = body.rstrip(b"\0")
            if _printable(text):
                report.texts.append(TextItem("JPEG comment", "COM", text.decode("latin-1")))
                level = NOTE if len(text) > 512 else INFO
                report.add(level, f"Comment of {len(text):,} bytes", repr(text[:120].decode("latin-1")), p + 4, len(body), "txt")
            else:
                report.add(ALERT, f"Binary comment segment ({len(body):,} bytes)", _describe_bytes(body), p + 4, len(body))
            regions.append((p + 4, p + 2 + length, "comment"))
        p += 2 + length
        if m == 0xDA:
            p = _scan_end(data, p)
    if report.end is None:
        report.add(NOTE, "No end of image marker", "The file is truncated or damaged.")
        return
    # files inside segments (Exif thumbnails are normal)
    for start, end, label in regions:
        covered = start
        for off, sig in scan(data, start, end):
            if off < covered:  # inside a file already reported (a ZIP's own directory, a thumbnail's parts)
                continue
            stop = min(file_end(data, off, sig) or end, end)
            covered = stop
            if sig.ext == "jpg" and label.startswith(("APP0 JFXX", "APP1 Exif", "APP2 MPF", "APP2 FPXR", "APP11", "APP13")):
                report.add(INFO, f"JPEG thumbnail inside {label}", "Cameras, editors and C2PA manifests embed previews.", off, 0)
                continue
            report.add(ALERT, f"{sig.name} inside {label}", "A file stored inside a metadata segment.", off, stop - off, sig.ext)
    _appended(report, data, report.end, phone)


def _marker_name(m: int) -> str:
    names = {0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2", 0xC4: "DHT", 0xDB: "DQT", 0xDA: "SOS", 0xDD: "DRI", 0xFE: "COM"}
    if 0xE0 <= m <= 0xEF:
        return f"APP{m - 0xE0}"
    return names.get(m, f"FF{m:02X}")


def _ident(body: bytes) -> str:
    z = body.find(b"\0")
    ident = body[: z if 0 < z < 40 else min(12, len(body))]
    return ident.decode("latin-1") if all(0x20 <= c < 0x7F for c in ident) else ""


# PNG ---------------------------------------------------------------------------------

_PNG_KNOWN = {
    b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"cICP", b"mDCV",
    b"cLLI", b"tEXt", b"zTXt", b"iTXt", b"bKGD", b"hIST", b"pHYs", b"sPLT", b"eXIf", b"tIME", b"acTL", b"fcTL",
    b"fdAT", b"oFFs", b"pCAL", b"sCAL", b"sTER", b"gIFg", b"gIFx", b"dSIG", b"iDOT", b"caBX", b"vpAg", b"orNT",
}
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _png_rows(width: int, height: int, depth: int, color: int, interlace: int) -> list[int]:
    """Byte length of every filtered row (filter byte included), in stream order."""
    bpp = _PNG_CHANNELS.get(color, 1) * depth

    def row(w):
        return 1 + (w * bpp + 7) // 8

    if not interlace:
        return [row(width)] * height
    out = []
    for x0, y0, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
        w = (width - x0 + dx - 1) // dx if width > x0 else 0
        h = (height - y0 + dy - 1) // dy if height > y0 else 0
        if w and h:
            out += [row(w)] * h
    return out


def _png(report: FileReport, data: bytes) -> None:
    n = len(data)
    p = 8
    idat = []
    ihdr = None
    last = None
    idat_runs = 0
    while p + 8 <= n:
        length, ctype = struct.unpack(">I4s", data[p : p + 8])
        if p + 12 + length > n:
            report.add(NOTE, f"Chunk {ctype!r} runs past the end of the file", offset=p)
            break
        body = data[p + 8 : p + 8 + length]
        crc = struct.unpack(">I", data[p + 8 + length : p + 12 + length])[0]
        name = ctype.decode("latin-1")
        report.structure.append(f"{p:>10,}  {name:<5} {length:>9,} bytes")
        if zlib.crc32(ctype + body) & 0xFFFFFFFF != crc:
            report.add(ALERT, f"{name} chunk checksum does not match",
                       "Its content changed after the file was written (edited by hand or by a hiding tool).", p, 0)
        if ctype == b"IHDR" and length >= 13:
            ihdr = struct.unpack(">IIBBBBB", body[:13])
        elif ctype == b"IDAT":
            if last != b"IDAT":
                idat_runs += 1
            idat.append(body)
        elif ctype in (b"tEXt", b"zTXt", b"iTXt"):
            _png_text(report, ctype, body, p)
        elif ctype not in _PNG_KNOWN:
            private = bool(ctype[1] & 0x20)
            report.add(NOTE if len(body) < 64 else ALERT,
                       f"{'Private' if private else 'Unknown'} chunk {name} ({length:,} bytes)",
                       _describe_bytes(body), p + 8, length)
        last = ctype
        p += 12 + length
        if ctype == b"IEND":
            report.end = p
            break
    if idat_runs > 1:
        report.add(NOTE, "Image data (IDAT) split by other chunks", "Valid but unusual; editors write it in one run.")
    if ihdr and idat:
        _png_stream(report, ihdr, b"".join(idat))
    if report.end is None:
        report.add(NOTE, "No IEND chunk", "The file is truncated or damaged.")
        return
    _appended(report, data, report.end)


def _png_text(report: FileReport, ctype: bytes, body: bytes, p: int) -> None:
    key, _, rest = body.partition(b"\0")
    try:
        if ctype == b"tEXt":
            text = rest.decode("latin-1")
        elif ctype == b"zTXt":
            text = zlib.decompress(rest[1:]).decode("latin-1")
        else:
            flag, _method = rest[0], rest[1]
            _lang, _, rest2 = rest[2:].partition(b"\0")
            _tkey, _, txt = rest2.partition(b"\0")
            text = (zlib.decompress(txt) if flag else txt).decode("utf-8", "replace")
    except (zlib.error, IndexError, UnicodeDecodeError) as e:
        report.add(ALERT, f"{ctype.decode()} chunk that does not decode", str(e), p + 8, len(body))
        return
    k = key.decode("latin-1")
    report.texts.append(TextItem(f"PNG {ctype.decode()}", k, text))
    raw = text.encode("utf-8", "replace")
    if k in ("XML:com.adobe.xmp", "Raw profile type exif", "Raw profile type APP1", "Raw profile type iptc", "Raw profile type 8bim", "icc"):
        return
    if _encoded(raw):
        report.add(ALERT, f"Text chunk {k!r} holds {len(raw):,} bytes of encoded data",
                   "Base64 or hex blobs in text chunks are a common hiding place.", p + 8, len(body), "txt")
    else:
        report.add(INFO if len(raw) <= 512 else NOTE, f"Text chunk {k!r} ({len(raw):,} bytes)", repr(text[:120]), p + 8, len(body), "txt")


def _png_stream(report: FileReport, ihdr: tuple, stream: bytes) -> None:
    width, height, depth, color, _c, _f, interlace = ihdr
    d = zlib.decompressobj()
    try:
        raw = d.decompress(stream)
    except zlib.error as e:
        report.add(NOTE, "Image data does not decompress", str(e))
        return
    if d.unused_data:
        report.add(ALERT, f"{len(d.unused_data):,} bytes after the end of the compressed image data",
                   "Inside the IDAT chunks but outside the zlib stream: no decoder reads them. " + _describe_bytes(d.unused_data))
    rows = _png_rows(width, height, depth, color, interlace)
    expected = sum(rows)
    if len(raw) > expected and not interlace and rows:
        extra = (len(raw) - expected) // rows[0]
        if extra:
            report.extra_rows = extra
            report.add(ALERT, f"{extra:,} hidden rows below the declared height of {height:,}",
                       "The compressed data holds a taller image than the header says; viewers show only the top. "
                       "The Hidden Content tool renders the full height.")
        left = len(raw) - expected - extra * rows[0]
        if left:
            report.add(NOTE, f"{left:,} extra bytes at the end of the decompressed image data")
    elif len(raw) > expected:
        report.add(ALERT, f"{len(raw) - expected:,} extra bytes in the decompressed image data")
    elif len(raw) < expected:
        report.add(NOTE, f"Image data is {expected - len(raw):,} bytes short", "The file is truncated or damaged.")
    pos = 0
    bad = 0
    types = []
    for r in rows:
        if pos < len(raw):
            types.append(raw[pos])
            if raw[pos] > 4:
                bad += 1
        pos += r
    if bad:
        report.add(ALERT, f"{bad:,} rows with an invalid filter byte",
                   "Filter bytes must be 0 to 4; other values hold data that decoders reject or ignore.")
    for label, kind, text in filter_messages(types):
        report.add(ALERT, f"Message in the row filter types: {kind}",
                   f"Read as {label}: {text!r}. Every row's filter type is the encoder's free choice and does not change "
                   "the pixels, so a sequence of them can carry bits; encoders choose by a fixed rule or by size, which "
                   "never spells out text.")
        break
    used = sorted(set(types))
    if len(types) >= 16 and len(used) > 1:
        counts = ", ".join(f"{_FILTER_NAMES.get(t, t)} {types.count(t):,}" for t in used)
        report.structure.append(f"{'':>10}  row filters: {counts}")


_FILTER_NAMES = {0: "None", 1: "Sub", 2: "Up", 3: "Average", 4: "Paeth"}


def _wordy(text: bytes) -> bool:
    """Text made of words: varied letters and spaces, not a repeated pattern."""
    head = text[:64]
    if len(head) < 12 or len(set(head)) < 8:
        return False
    letters = sum(1 for b in head if 65 <= b <= 90 or 97 <= b <= 122 or b == 32)
    return letters >= 0.7 * len(head) and (b" " in head or len(set(head)) >= 16)


def filter_messages(types: list[int]) -> list[tuple[str, str, str]]:
    """Readable content in a PNG's sequence of row filter types, read as bits
    in the usual ways (lowest bit of each type, type not None, two bits per
    type, the second of two used types as 1), most or least significant bit
    of each byte first: (reading, content kind, preview) per hit."""
    from gui.sherloq_app.core.stego_extract import _classify

    if len(types) < 64:
        return []
    t = [min(x, 255) for x in types]
    used = sorted(set(t))
    streams = [
        ("lowest bit of each filter type", [x & 1 for x in t]),
        ("filter type other than None as 1", [int(x != 0) for x in t]),
        ("two bits per filter type", [b for x in t for b in ((x >> 1) & 1, x & 1)]),
    ]
    if len(used) == 2:
        streams.append((f"{_FILTER_NAMES.get(used[1], used[1])} as 1, {_FILTER_NAMES.get(used[0], used[0])} as 0", [int(x == used[1]) for x in t]))
    out = []
    for label, bits in streams:
        n = len(bits) // 8 * 8
        if n < 64:
            continue
        for msb in (True, False):
            data = bytearray()
            for i in range(0, n, 8):
                byte = 0
                for j in range(8):
                    byte |= bits[i + j] << (7 - j if msb else j)
                data.append(byte)
            kind, _score, start, _length = _classify(bytes(data), len(data))
            body = bytes(data[start:])
            if kind.startswith("text") and not _wordy(body[: max(printable_run(body), 1)]):
                continue  # runs of one filter type read as 'UUUU' or 'TQTU': printable, but not words
            if kind:
                text = body[: max(printable_run(body), 16)].decode("latin-1")[:120]
                out.append((f"{label}, {'most' if msb else 'least'} significant bit first", kind, text))
    return out


def _encoded(raw: bytes) -> bool:
    """A long base64 or hex blob rather than prose."""
    import re

    compact = re.sub(rb"\s", b"", raw)
    if len(compact) < 256 or raw.count(b" ") > 0.02 * len(raw):
        return False
    return bool(re.fullmatch(rb"[A-Za-z0-9+/]+={0,2}", compact) or re.fullmatch(rb"[0-9a-fA-F]+", compact))


def png_full_height(data: bytes, extra_rows: int):
    """The PNG decoded with its header height raised by ``extra_rows`` (a PIL
    image), to show rows hidden below the declared height."""
    from PIL import Image

    p = 8
    out = bytearray(data)
    while p + 8 <= len(out):
        length, ctype = struct.unpack(">I4s", out[p : p + 8])
        if ctype == b"IHDR":
            height = struct.unpack(">I", out[p + 12 : p + 16])[0] + extra_rows
            out[p + 12 : p + 16] = struct.pack(">I", height)
            out[p + 8 + length : p + 12 + length] = struct.pack(">I", zlib.crc32(bytes(out[p + 4 : p + 8 + length])) & 0xFFFFFFFF)
            break
        p += 12 + length
    im = Image.open(io.BytesIO(bytes(out)))
    im.load()
    return im


# GIF ---------------------------------------------------------------------------------


def _gif_blocks(data: bytes, p: int) -> tuple[bytes, int]:
    out = bytearray()
    n = len(data)
    while p < n:
        size = data[p]
        p += 1
        if size == 0:
            break
        out += data[p : p + size]
        p += size
    return bytes(out), p


def _gif(report: FileReport, data: bytes) -> None:
    n = len(data)
    if n < 13:
        return
    packed = data[10]
    p = 13 + (3 * (2 ** ((packed & 7) + 1)) if packed & 0x80 else 0)
    frames = 0
    while p < n:
        b = data[p]
        if b == 0x3B:
            report.end = p + 1
            report.structure.append(f"{p:>10,}  trailer")
            break
        if b == 0x21 and p + 1 < n:
            label = data[p + 1]
            start = p
            if label == 0xFF and p + 2 < n:
                app = data[p + 3 : p + 3 + data[p + 2]]
                body, p = _gif_blocks(data, p + 3 + data[p + 2])
                report.structure.append(f"{start:>10,}  application {app.decode('latin-1')!r}")
                if app[:8] not in (b"NETSCAPE", b"ANIMEXTS", b"XMP Data", b"ICCRGBG1", b"MGK8BIM0", b"MGKIPTC0"):
                    report.add(NOTE, f"Unknown application extension {app.decode('latin-1')!r} ({len(body):,} bytes)",
                               _describe_bytes(body), start, p - start)
            else:
                body, p = _gif_blocks(data, p + 2)
                report.structure.append(f"{start:>10,}  extension 0x{label:02X} {len(body):,} bytes")
                if label == 0xFE:
                    report.texts.append(TextItem("GIF comment", "comment", body.decode("latin-1")))
                    level = ALERT if not _printable(body) else INFO if len(body) <= 512 else NOTE
                    report.add(level, f"Comment extension ({len(body):,} bytes)", _describe_bytes(body), start, p - start, "txt")
                elif label == 0x01:
                    report.add(NOTE, "Plain text extension", _describe_bytes(body[12:]), start, p - start)
            continue
        if b == 0x2C and p + 10 <= n:
            frames += 1
            flags = data[p + 9]
            p += 10 + (3 * (2 ** ((flags & 7) + 1)) if flags & 0x80 else 0)
            _, p = _gif_blocks(data, p + 1)
            continue
        report.add(ALERT, f"Unexpected byte 0x{b:02X} in the block sequence", _describe_bytes(data[p:]), p, n - p)
        return
    report.structure.insert(0, f"{frames} frame(s)")
    if report.end is None:
        report.add(NOTE, "No GIF trailer", "The file is truncated or damaged.")
        return
    _appended(report, data, report.end)


# BMP ---------------------------------------------------------------------------------


def _bmp(report: FileReport, data: bytes) -> None:
    n = len(data)
    if n < 54:
        return
    size, offset, header = struct.unpack("<I4xII", data[2:18])
    width, height, _planes, bpp, comp = struct.unpack("<iiHHI", data[18:34])
    colors = struct.unpack("<I", data[46:50])[0] if header >= 40 else 0
    palette = (colors or (1 << bpp if bpp <= 8 else 0)) * 4
    masks = 12 if comp == 3 and header == 40 else 0
    used = 14 + header + masks + palette
    report.structure.append(f"{width} x {abs(height)} pixels, {bpp} bits, compression {comp}, pixels at {offset:,}")
    if offset > used:
        gap = data[used:offset]
        if gap.strip(b"\0"):
            report.add(ALERT, f"{len(gap):,} bytes between the headers and the pixels", _describe_bytes(gap), used, len(gap))
    if comp in (0, 3) and bpp in (1, 4, 8, 16, 24, 32):
        stride = (width * bpp + 31) // 32 * 4
        end = offset + stride * abs(height)
        pad = stride - (width * bpp + 7) // 8
        if pad and end <= n:
            import numpy as np

            rows = np.frombuffer(data[offset:end], np.uint8).reshape(abs(height), stride)[:, stride - pad :]
            if rows.any():
                report.add(ALERT, f"Nonzero row padding in {int(rows.any(1).sum()):,} rows",
                           "The bytes that pad each row to 4 bytes are unused and should be zero.")
        report.end = end
    else:
        report.end = size if 0 < size <= n else None
    if report.end is not None and size > report.end:
        report.end = size  # some writers pad to the declared size
    if report.end is not None and report.end < n:
        _appended(report, data, report.end)


# RIFF (WebP) ---------------------------------------------------------------------------

_WEBP_KNOWN = {b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP", b"EXIF", b"XMP ", b"C2PA"}


def _webp(report: FileReport, data: bytes) -> None:
    n = len(data)
    riff = struct.unpack("<I", data[4:8])[0]
    end = min(8 + riff, n)
    p = 12
    while p + 8 <= end:
        fourcc, size = struct.unpack("<4sI", data[p : p + 8])
        report.structure.append(f"{p:>10,}  {fourcc.decode('latin-1'):<5} {size:>9,} bytes")
        if fourcc not in _WEBP_KNOWN:
            report.add(ALERT, f"Unknown chunk {fourcc.decode('latin-1')!r} ({size:,} bytes)",
                       _describe_bytes(data[p + 8 : p + 8 + size]), p + 8, size)
        p += 8 + size + (size & 1)
    report.end = 8 + riff
    if report.end < n:
        _appended(report, data, report.end)


# Entry point -------------------------------------------------------------------------------


def analyse_bytes(data: bytes) -> FileReport:
    head = data[:16]
    if head.startswith(b"\xff\xd8\xff"):
        fmt, parse = "JPEG", _jpeg
    elif head.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt, parse = "PNG", _png
    elif head[:6] in (b"GIF87a", b"GIF89a"):
        fmt, parse = "GIF", _gif
    elif head.startswith(b"BM"):
        fmt, parse = "BMP", _bmp
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        fmt, parse = "WebP", _webp
    else:
        fmt, parse = "unparsed", None
    report = FileReport(fmt, len(data), None)
    if parse is not None:
        try:
            parse(report, data)
        except (struct.error, IndexError, ValueError) as e:
            report.add(NOTE, "The structure could not be read to the end", f"{type(e).__name__}: {e}")
    else:
        report.add(INFO, "Container not parsed", "Only the signature scan below applies to this format.")
        for off, sig in scan(data, 1):
            report.add(NOTE, f"{sig.name} signature at byte {off:,}", "", off, (file_end(data, off, sig) or len(data)) - off, sig.ext)
    _polyglot(report, data)
    return report


def _polyglot(report: FileReport, data: bytes) -> None:
    """A ZIP central directory anywhere makes the file a valid archive too."""
    if b"PK\x05\x06" not in data[-65_600:]:
        return
    import zipfile

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
    except (zipfile.BadZipFile, ValueError, OSError):
        return
    shown = ", ".join(names[:8]) + (" ..." if len(names) > 8 else "")
    report.add(ALERT, f"The file is also a ZIP archive with {len(names)} entr{'y' if len(names) == 1 else 'ies'}",
               f"Rename it to .zip to open it: {shown}")


def analyse(path: str) -> FileReport:
    with open(path, "rb") as f:
        return analyse_bytes(f.read())


def carve(path: str, finding: Finding) -> bytes:
    with open(path, "rb") as f:
        f.seek(finding.offset or 0)
        return f.read(finding.length)
