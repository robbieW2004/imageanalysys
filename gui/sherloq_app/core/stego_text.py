"""Text steganography: messages hidden in the text the file carries.

Images carry text: EXIF descriptions and the Windows XP tags, IPTC captions,
XMP properties, PNG text chunks, JPEG and GIF comments, and the file name.
Text can hold a message without showing it:

* Unicode tag characters (U+E0000 to U+E007F) mirror ASCII and render as
  nothing; "ASCII smuggling" (Riley Goodside, Johann Rehberger, 2024) hides
  instructions for language models this way. Legitimate use is limited to
  emoji subdivision flags.
* Variation selectors (U+FE00 to U+FE0F, U+E0100 to U+E01EF) are 256
  invisible characters: Paul Butler (2025) hides one byte per selector
  after any character, bytes 0 to 15 as U+FE00 to U+FE0F and 16 to 255 as
  U+E0100 to U+E01EF. A single selector after an emoji or ideograph is
  normal; a run of them is not.
* Zero width characters (U+200B to U+200F, U+2060 to U+2064, U+FEFF, ...)
  carry bits in tools such as StegCloak (U+200C, U+200D, U+2061 to U+2064,
  two bits per character, LZUTF8 compressed and optionally encrypted) and
  many small encoders with two to four symbols; the generic decoder tries
  every symbol assignment.
* SNOW (Matthew Kwan) appends spaces and tabs to line ends: after a tab
  marking the start, each run of 0 to 7 spaces ended by a tab is three bits,
  optionally compressed with a fixed Huffman table and encrypted.
* Homoglyphs: Cyrillic or Greek letters that look Latin, swapped into Latin
  words, carry one bit per substitutable letter.

Every field is checked, and the raw bytes are scanned for the UTF-8
encodings of these characters so text in segments no parser reads is
found too. Normal uses (a byte order mark, emoji joined by U+200D, joiners
in Arabic or Indic text, a single variation selector) are not flagged.
"""

from __future__ import annotations

import io
import os
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import permutations

# characters that render as nothing (or as blank space) in most fonts
ZERO_WIDTH = {
    0x200B: "ZWSP", 0x200C: "ZWNJ", 0x200D: "ZWJ", 0x200E: "LRM", 0x200F: "RLM",
    0x202A: "LRE", 0x202B: "RLE", 0x202C: "PDF", 0x202D: "LRO", 0x202E: "RLO",
    0x2060: "WJ", 0x2061: "FA", 0x2062: "IT", 0x2063: "IS", 0x2064: "IP",
    0x2066: "LRI", 0x2067: "RLI", 0x2068: "FSI", 0x2069: "PDI",
    0xFEFF: "BOM", 0x180E: "MVS", 0x034F: "CGJ", 0x061C: "ALM",
    0x115F: "HCF", 0x1160: "HJF", 0x3164: "HF", 0xFFA0: "HWHF",
}  # fmt: skip
STEGCLOAK = (0x200C, 0x200D, 0x2061, 0x2062, 0x2063, 0x2064)
MIN_ZERO_WIDTH = 4  # unexplained invisible characters needed to flag a field
MIN_SNOW_LINES = 2

# Latin look-alikes in Cyrillic and Greek
HOMOGLYPHS = set("аеорсухіјѕԁԛԝӏһԍАВЕКМНОРСТУХІЈЅοαυνκιτρΑΒΕΖΗΙΚΜΝΟΡΤΥΧ")
# the substitution the encoder uses (each Latin letter here carries one bit)
SUBSTITUTE = dict(zip("aeopcyxijsdqwhABEKMHOPCTXIJS", "аеорсухіјѕԁԛԝһАВЕКМНОРСТХІЈЅ"))

# SNOW's fixed Huffman table for ASCII (codes for bytes 0 to 255), from
# huffcode.h of SNOW by Matthew Kwan, Copyright (C) 1999, Apache License 2.0
_SNOW_HUFFMAN = (
    "010011101110011001000 010011101110011001001 010011101110011001010 010011101110011001011 "
    "010011101110011001100 010011101110011001101 010011101110011001110 010011101110011001111 "
    "101100010101 0100100 101101 010011101110011010000 0100111011100111 010011101110011010001 "
    "010011101110011010010 010011101110011010011 010011101110011010100 010011101110011010101 "
    "010011101110011010110 010011101110011010111 010011101110011011000 010011101110011011001 "
    "010011101110011011010 010011101110011011011 010011101110011011100 010011101110011011101 "
    "010011101110011011110 010011101110001 010011101110011011111 01001110111000000000 "
    "01001110111000000001 01001110111000000010 111 0100101000 101100100 10111111111 101111010010 "
    "1011000101000 0010100010101 00101011 101111110 00100011 010010101 101111010011 1010110 10111110 "
    "101000 101111001 0010000 01001011 101100101 001010101 001010011 1011110111 1011001100 0100101001 "
    "1010011001 001010000 101111000 10111111110 01001110110 10100101010 10111101000 1010010100 "
    "0010100011 01001111 1011110110 101100011 101001101 00100010 001010010 1011000000 1011001101 "
    "0111000 10110000011 10110001011 001010100 101100111 101001011 101100001 010011100 1010011110001 "
    "101001110 10100100 10101110 1011110101 10100111101 1011000100 10110000010 0100111010 "
    "010011101111 101001111001 001010001011 101001010111 1011000101001 10111111100 00101000100 0101 "
    "001001 110110 01000 1100 101010 011101 10001 0011 1010011111 0100110 01111 101110 0001 0110 "
    "100001 10111111101 11010 0000 1001 110111 0111001 001011 10101111 100000 1010011000 "
    "1010011110000 101001010110 0100111011101 0010100010100 01001110111000000011 "
    "010011101110000001000 010011101110000001001 010011101110000001010 010011101110000001011 "
    "010011101110000001100 010011101110000001101 010011101110000001110 010011101110000001111 "
    "010011101110000010000 010011101110000010001 010011101110000010010 010011101110000010011 "
    "010011101110000010100 010011101110000010101 010011101110000010110 010011101110000010111 "
    "010011101110000011000 010011101110000011001 010011101110000011010 010011101110000011011 "
    "010011101110000011100 010011101110000011101 010011101110000011110 010011101110000011111 "
    "010011101110000100000 010011101110000100001 010011101110000100010 010011101110000100011 "
    "010011101110000100100 010011101110000100101 010011101110000100110 010011101110000100111 "
    "010011101110000101000 010011101110000101001 010011101110000101010 010011101110000101011 "
    "010011101110000101100 010011101110000101101 010011101110000101110 010011101110000101111 "
    "010011101110000110000 010011101110000110001 010011101110000110010 010011101110000110011 "
    "010011101110000110100 010011101110000110101 010011101110000110110 010011101110000110111 "
    "010011101110000111000 010011101110000111001 010011101110000111010 010011101110000111011 "
    "010011101110000111100 010011101110000111101 010011101110000111110 010011101110000111111 "
    "010011101110010000000 010011101110010000001 010011101110010000010 010011101110010000011 "
    "010011101110010000100 010011101110010000101 010011101110010000110 010011101110010000111 "
    "010011101110010001000 010011101110010001001 010011101110010001010 010011101110010001011 "
    "010011101110010001100 010011101110010001101 010011101110010001110 010011101110010001111 "
    "010011101110010010000 010011101110010010001 010011101110010010010 010011101110010010011 "
    "010011101110010010100 010011101110010010101 010011101110010010110 010011101110010010111 "
    "010011101110010011000 010011101110010011001 010011101110010011010 010011101110010011011 "
    "010011101110010011100 010011101110010011101 010011101110010011110 010011101110010011111 "
    "010011101110010100000 010011101110010100001 010011101110010100010 010011101110010100011 "
    "010011101110010100100 010011101110010100101 010011101110010100110 010011101110010100111 "
    "010011101110010101000 010011101110010101001 010011101110010101010 010011101110010101011 "
    "010011101110010101100 010011101110010101101 010011101110010101110 010011101110010101111 "
    "010011101110010110000 010011101110010110001 010011101110010110010 010011101110010110011 "
    "010011101110010110100 010011101110010110101 010011101110010110110 010011101110010110111 "
    "010011101110010111000 010011101110010111001 010011101110010111010 010011101110010111011 "
    "010011101110010111100 010011101110010111101 010011101110010111110 010011101110010111111 "
    "010011101110011000000 010011101110011000001 010011101110011000010 010011101110011000011 "
    "010011101110011000100 010011101110011000101 010011101110011000110 010011101110011000111 "
).split()


@dataclass
class TextField:
    source: str
    text: str


@dataclass
class Hidden:
    source: str
    method: str
    count: int  # carrier characters (or lines, or letters)
    decoded: str | None  # readable message, when one decodes
    note: str = ""
    payload: bytes = b""

    @property
    def readable(self) -> bool:
        return bool(self.decoded)


@dataclass
class TextReport:
    fields: list[TextField] = field(default_factory=list)
    hidden: list[Hidden] = field(default_factory=list)
    benign: list[str] = field(default_factory=list)  # explained invisible characters

    @property
    def found(self) -> bool:
        return bool(self.hidden)

    def summary_lines(self) -> list[str]:
        out = []
        if not self.hidden:
            out.append(f"No hidden text in {len(self.fields)} text fields or in the raw bytes.")
        for h in self.hidden:
            msg = f"{h.source}: {h.method}, {h.count} carriers"
            if h.decoded:
                msg += f": “{h.decoded[:200]}”"
            if h.note:
                msg += f" ({h.note})"
            out.append(msg)
        out.extend(self.benign)
        return out


# harvesting ---------------------------------------------------------------------


def _text_of(v) -> str | None:
    if isinstance(v, str):
        return v
    if isinstance(v, bytes):
        try:
            return v.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return None


def _relatin(s: str) -> str:
    """EXIF ASCII values come back decoded as Latin-1; text written as UTF-8
    (as most tools do) is recovered."""
    if any(ord(c) > 127 for c in s):
        try:
            return s.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return s


def _xp(v) -> str | None:
    if isinstance(v, (tuple, list)):
        v = bytes(v)
    if isinstance(v, bytes):
        try:
            return v.decode("utf-16-le").rstrip("\x00")
        except UnicodeDecodeError:
            return None
    return v if isinstance(v, str) else None


def _walk(prefix: str, v, out: list[TextField]) -> None:
    if isinstance(v, str):
        if v.strip(" \n\r\t") or any(ord(c) > 127 for c in v):
            out.append(TextField(prefix, v))
    elif isinstance(v, dict):
        for k, x in v.items():
            _walk(f"{prefix} {k}", x, out)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _walk(prefix, x, out)


def harvest(data: bytes, filename: str | None = None) -> list[TextField]:
    """Every text field: file name, image info and PNG text, EXIF (IFD0, Exif,
    GPS, XP tags, UserComment), IPTC and XMP properties."""
    from PIL import Image, IptcImagePlugin

    out: list[TextField] = []
    if filename:
        out.append(TextField("File name", os.path.basename(filename)))
    try:
        im = Image.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return out
    seen = set()
    for k, v in (im.info or {}).items():
        if k in ("exif", "icc_profile", "xmp", "XML:com.adobe.xmp", "photoshop", "adobe", "jfif"):
            continue
        t = _text_of(v)
        if t is not None and (k, t) not in seen:
            seen.add((k, t))
            out.append(TextField(f"Info {k}", t))
    for k, v in (getattr(im, "text", None) or {}).items() if hasattr(im, "text") else ():
        t = _text_of(v)
        if t is not None and (k, t) not in seen and k not in ("XML:com.adobe.xmp",):
            seen.add((k, t))
            out.append(TextField(f"PNG text {k}", t))
    try:
        from PIL.ExifTags import GPSTAGS, TAGS

        exif = im.getexif()
        ifds = [("EXIF", dict(exif))]
        for tag, name in ((0x8769, "EXIF Exif"), (0x8825, "EXIF GPS")):
            try:
                ifds.append((name, dict(exif.get_ifd(tag))))
            except Exception:  # noqa: BLE001
                pass
        from gui.sherloq_app.core.gen_metadata import user_comment

        for name, ifd in ifds:
            names = GPSTAGS if name == "EXIF GPS" else TAGS
            for tag, v in ifd.items():
                label = f"{name} {names.get(tag, hex(tag))}"
                if 0x9C9B <= tag <= 0x9C9F:
                    t = _xp(v)
                elif tag == 0x9286:
                    t = user_comment(v)
                elif isinstance(v, str):
                    t = _relatin(v.strip("\x00"))
                else:
                    t = _text_of(v.rstrip(b"\x00")) if isinstance(v, bytes) and len(v) < 65536 else None
                if t and t.strip("\x00 "):
                    out.append(TextField(label, t))
    except Exception:  # noqa: BLE001
        pass
    try:
        iptc = IptcImagePlugin.getiptcinfo(im) or {}
        for (rec, ds), v in iptc.items():
            for x in v if isinstance(v, list) else [v]:
                t = _text_of(x)
                if t and rec == 2:
                    out.append(TextField(f"IPTC 2:{ds}", t))
    except Exception:  # noqa: BLE001
        pass
    if b"xmpmeta" in data:
        from gui.sherloq_app.core import xmp_history

        for pk in xmp_history.find_packets(data):
            _walk(f"XMP {pk.source}", pk.props, out)
    return out


# decoders -----------------------------------------------------------------------


def _readable(s: str) -> bool:
    if len(s) < 2:
        return False
    ok = sum(c.isprintable() or c in "\n\r\t" for c in s)
    return ok >= 0.9 * len(s) and any(c.isalnum() for c in s)


def _utf8(b: bytes) -> str | None:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if _readable(s) else None


def _bits_to_bytes(bits: list[int], msb: bool = True) -> bytes:
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        chunk = bits[i : i + 8]
        if not msb:
            chunk = chunk[::-1]
        v = 0
        for b in chunk:
            v = (v << 1) | b
        out.append(v)
    return bytes(out)


def _is_emoji(c: str) -> bool:
    cp = ord(c)
    return cp >= 0x1F000 or 0x2600 <= cp <= 0x27BF or 0x2190 <= cp <= 0x21FF or cp in (0x2640, 0x2642, 0x2695, 0x2696, 0x2708, 0x2764)


def _is_complex_script(c: str) -> bool:
    cp = ord(c)
    return 0x0590 <= cp <= 0x08FF or 0x0900 <= cp <= 0x0DFF or 0xFB1D <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFC or 0x1780 <= cp <= 0x18AF


def tag_smuggling(text: str) -> list[tuple[str, int]]:
    """ASCII hidden in tag characters (decoded text, character count), with
    emoji subdivision flags (black flag + tags + cancel tag) left out."""
    out = []
    for m in re.finditer("[\U000e0000-\U000e007f]+", text):
        run = m.group()
        prev = text[m.start() - 1] if m.start() else ""
        if prev == "\U0001f3f4" and run.endswith("\U000e007f") and len(run) <= 8:
            continue
        s = "".join(chr(ord(c) - 0xE0000) for c in run if 0x20 <= ord(c) - 0xE0000 < 0x7F or ord(c) - 0xE0000 in (9, 10, 13))
        out.append((s, len(run)))
    return out


def selector_smuggling(text: str) -> list[tuple[bytes, int]]:
    """Bytes in runs of two or more variation selectors (Paul Butler's mapping)."""
    out = []
    for m in re.finditer("[︀-️\U000e0100-\U000e01ef]{2,}", text):
        b = bytes(ord(c) - 0xFE00 if ord(c) < 0xE0000 else ord(c) - 0xE0100 + 16 for c in m.group())
        out.append((b, len(m.group())))
    return out


def lzutf8_decompress(data: bytes) -> bytes:
    """LZUTF8 (Rotem Dan) block decompression: bytes are UTF-8 literals except
    sequences starting 110xxxxx or 111xxxxx followed by a byte below 128,
    which copy (low 5 bits) bytes from (next byte, or next two bytes big
    endian) back."""
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        v = data[i]
        if v >> 6 != 3 or i == n - 1 or data[i + 1] >> 7 == 1:
            out.append(v)
            i += 1
            continue
        length = v & 31
        if v >> 5 == 6:
            dist = data[i + 1]
            i += 2
        else:
            if i + 2 >= n:
                break
            dist = (data[i + 1] << 8) | data[i + 2]
            i += 3
        start = len(out) - dist
        if dist <= 0 or start < 0:
            raise ValueError("bad LZUTF8 pointer")
        for k in range(length):
            out.append(out[start + k])
    return bytes(out)


def stegcloak(run: str) -> tuple[str, str | None, bytes]:
    """Decode a StegCloak stream: (mode, message or None, payload bytes)."""
    z = [chr(c) for c in STEGCLOAK]
    if len(run) < 3 or run[0] not in z[:4]:
        raise ValueError("not a StegCloak stream")
    pairs = [z[0] + z[1], z[0] + z[2], z[0] + z[3], z[1] + z[2], z[1] + z[3], z[2] + z[3]]
    a, b = pairs[z.index(run[0])]
    body = run[1:].replace(z[5], b + b).replace(z[4], a + a)
    flag = z.index(body[0])
    if flag > 2 or any(c not in z[:4] for c in body[1:]):
        raise ValueError("not a StegCloak stream")
    bits = "".join(format(z.index(c), "02b") for c in body[1:])
    payload = bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits) - 7, 8))
    mode = ("encrypted with HMAC", "encrypted", "not encrypted")[flag]
    if flag < 2:
        return mode, None, payload
    try:
        msg = lzutf8_decompress(bytes(255 - x for x in payload)).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return mode, None, payload
    return mode, msg, payload


def generic_zero_width(seq: str) -> tuple[str | None, str]:
    """Brute force over symbol assignments of a zero width character sequence:
    binary (8 bit bytes, either bit order), binary with a separator between
    characters, base 4 (four digits per byte). Returns (message, scheme)."""
    syms = sorted(set(seq))
    best: tuple[float, str, str] | None = None

    def consider(s: str | None, scheme: str):
        nonlocal best
        if s and _readable(s):
            score = sum(c.isalnum() or c == " " for c in s) / len(s) + 0.001 * len(s)
            if best is None or score > best[0]:
                best = (score, s, scheme)

    k = len(syms)
    if k == 2:
        for zero, one in permutations(syms):
            bits = [1 if c == one else 0 for c in seq]
            for msb in (True, False):
                consider(_utf8(_bits_to_bytes(bits, msb)), f"binary, U+{ord(zero):04X} = 0, U+{ord(one):04X} = 1")
    if k == 3:
        for sep in syms:
            rest = [c for c in syms if c != sep]
            for zero, one in permutations(rest):
                groups = [g for g in seq.split(sep) if g]
                try:
                    s = "".join(chr(int("".join("1" if c == one else "0" for c in g), 2)) for g in groups)
                except (ValueError, OverflowError):
                    continue
                consider(s, f"binary per character, U+{ord(sep):04X} separates")
                bits = [1 if c == one else 0 for c in seq if c != sep]
                consider(_utf8(_bits_to_bytes(bits)), f"binary, U+{ord(sep):04X} ignored")
    if k == 4:
        for perm in permutations(syms):
            digit = {c: i for i, c in enumerate(perm)}
            vals = [digit[c] for c in seq]
            b = bytes(
                (vals[i] << 6) | (vals[i + 1] << 4) | (vals[i + 2] << 2) | vals[i + 3] for i in range(0, len(vals) - 3, 4)
            )
            consider(_utf8(b), "base 4, " + ", ".join(f"U+{ord(c):04X} = {i}" for i, c in enumerate(perm)))
    return (best[1], best[2]) if best else (None, "")


def _explained(text: str, i: int) -> str | None:
    """Why the invisible character at i is normal, or None."""
    c = ord(text[i])
    prev = text[i - 1] if i else ""
    nxt = text[i + 1] if i + 1 < len(text) else ""
    if c == 0xFEFF and i == 0:
        return "byte order mark"
    if c == 0x200D and prev and nxt and (_is_emoji(prev) or prev in "️") and _is_emoji(nxt):
        return "emoji joiner"
    if c in (0x200C, 0x200D) and (prev and _is_complex_script(prev) or nxt and _is_complex_script(nxt)):
        return "joiner in Arabic or Indic text"
    if c in (0x200E, 0x200F, 0x061C, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069):
        if any(_is_complex_script(x) for x in text):
            return "direction mark in right to left text"
    return None


def snow(text: str) -> tuple[int, list[int]]:
    """SNOW extraction: (lines carrying whitespace after the start tab, bits)."""
    bits: list[int] = []
    started = False
    lines = 0
    for line in re.split(r"\r\n|\n|\r", text):
        m = re.search(r"[ \t]+$", line)
        if not m:
            continue
        ws = m.group()
        if not started:
            if ws[0] != "\t":
                continue
            started = True
            ws = ws[1:]
            if not ws:
                continue
        lines += 1
        spc = 0
        for ch in ws + "\0":
            if ch == " ":
                spc += 1
            elif ch == "\t" or (ch == "\0" and spc > 0):
                if spc > 7:
                    return lines, []
                bits += [spc & 1, (spc >> 1) & 1, (spc >> 2) & 1]
                spc = 0
    return lines, bits


def snow_huffman(bits: list[int]) -> bytes:
    table = {code: i for i, code in enumerate(_SNOW_HUFFMAN)}
    out = bytearray()
    cur = ""
    for b in bits:
        cur += "1" if b else "0"
        if cur in table:
            out.append(table[cur])
            cur = ""
        elif len(cur) > 24:
            break
    return bytes(out)


def homoglyph_words(text: str) -> list[str]:
    """Words that mix Latin letters with Cyrillic or Greek look-alikes."""
    out = []
    for w in re.findall(r"\w+", text):
        if any(c in HOMOGLYPHS for c in w) and any("a" <= c.lower() <= "z" for c in w):
            out.append(w)
    return out


# analysis -----------------------------------------------------------------------


def analyse_text(source: str, text: str, report: TextReport) -> None:
    for s, n in tag_smuggling(text):
        report.hidden.append(Hidden(source, "Unicode tag characters (ASCII smuggling)", n, s or None))
    for b, n in selector_smuggling(text):
        report.hidden.append(
            Hidden(source, "Variation selector run (one byte per selector)", n, _utf8(b), "" if _utf8(b) else "not text", b)
        )
    # zero width characters not explained by normal use
    odd, why = [], {}
    for i, ch in enumerate(text):
        if ord(ch) in ZERO_WIDTH:
            reason = _explained(text, i)
            if reason:
                why[reason] = why.get(reason, 0) + 1
            else:
                odd.append(ch)
    for reason, n in why.items():
        report.benign.append(f"{source}: {n} invisible character{'s' if n > 1 else ''} explained ({reason}).")
    if len(odd) >= MIN_ZERO_WIDTH:
        seq = "".join(odd)
        names = ", ".join(sorted({ZERO_WIDTH[ord(c)] for c in odd}))
        if set(seq) <= {chr(c) for c in STEGCLOAK} and set(seq) & {chr(c) for c in STEGCLOAK[2:]}:
            run = max(re.findall("[" + "".join(chr(c) for c in STEGCLOAK) + "]+", text), key=len)
            try:
                mode, msg, payload = stegcloak(run)
                report.hidden.append(Hidden(source, f"StegCloak zero width stream, {mode}", len(run), msg, "" if msg else "encrypted payload, password needed", payload))
                return
            except (ValueError, IndexError):
                pass
        msg, scheme = generic_zero_width(seq)
        report.hidden.append(
            Hidden(source, f"Zero width characters ({names})", len(odd), msg, scheme if msg else "no plain encoding decodes: compressed, encrypted or an unknown scheme")
        )
    lines, bits = snow(text)
    if lines >= MIN_SNOW_LINES or (lines and len(bits) >= 24):
        plain = _utf8(_bits_to_bytes(bits).rstrip(b"\x00"))
        packed = _utf8(snow_huffman(bits).rstrip(b"\x00")) if not plain else None
        msg = plain or packed
        note = "SNOW, plain" if plain else ("SNOW, Huffman compressed" if packed else "trailing tabs and spaces; encrypted or not SNOW")
        report.hidden.append(Hidden(source, "Trailing whitespace (SNOW)", lines, msg, note))
    words = homoglyph_words(text)
    if words:
        bits = [1 if c in HOMOGLYPHS else 0 for c in text if c in HOMOGLYPHS or c in SUBSTITUTE]
        msg = _utf8(_bits_to_bytes(bits).rstrip(b"\x00"))  # unused letters read as zero bits
        report.hidden.append(
            Hidden(source, "Homoglyphs (Cyrillic or Greek letters in Latin words)", sum(c in HOMOGLYPHS for w in words for c in w), msg, ", ".join(words[:6]))
        )


# raw scan: UTF-8 encodings of tag characters, variation selectors and zero width characters
_RAW = re.compile(
    rb"(?:\xf3\xa0[\x80\x81\x84-\x87][\x80-\xbf]|\xe2\x80[\x8b-\x8f\xaa-\xae]|\xe2\x81[\xa0-\xa4\xa6-\xa9]|\xef\xb8[\x80-\x8f])"
)


def raw_scan(data: bytes, gap: int = 48, min_chars: int = MIN_ZERO_WIDTH) -> list[tuple[int, str]]:
    """Clusters of encoded invisible characters anywhere in the file:
    (offset, decoded text of the cluster)."""
    out = []
    hits = [m.span() for m in _RAW.finditer(data)]
    i = 0
    while i < len(hits):
        j = i
        while j + 1 < len(hits) and hits[j + 1][0] - hits[j][1] <= gap:
            j += 1
        if j - i + 1 >= min_chars:
            a, b = hits[i][0], hits[j][1]
            a0 = max(0, a - gap)
            out.append((a, data[a0 : b + gap].decode("utf-8", "ignore")))
        i = j + 1
    return out


def _carriers(text: str) -> str:
    return "".join(c for c in text if ord(c) in ZERO_WIDTH or 0xFE00 <= ord(c) <= 0xFE0F or 0xE0000 <= ord(c) <= 0xE01EF)


def analyse(data: bytes, filename: str | None = None) -> TextReport:
    report = TextReport(harvest(data, filename))
    for f in report.fields:
        analyse_text(f.source, f.text, report)
    known = [_carriers(f.text) for f in report.fields]
    for off, text in raw_scan(data):
        c = _carriers(text)
        if c and not any(c in k or k and k in c for k in known if k):
            analyse_text(f"Raw bytes at offset {off:,}", text, report)
    return report


def check_file(path: str) -> TextReport:
    with open(path, "rb") as f:
        return analyse(f.read(), path)


def visible(text: str, limit: int = 2000) -> str:
    """The text with every invisible character shown as a bracketed name."""
    out = []
    for c in text[:limit]:
        cp = ord(c)
        if cp in ZERO_WIDTH:
            out.append(f"⟦{ZERO_WIDTH[cp]}⟧")
        elif 0xE0000 <= cp <= 0xE007F:
            ch = chr(cp - 0xE0000)
            out.append(f"⟦tag {ch if ch.isprintable() else hex(cp)}⟧")
        elif 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:
            out.append(f"⟦VS{cp - 0xFE00 + 1 if cp < 0xE0000 else cp - 0xE0100 + 17}⟧")
        elif c == "\t":
            out.append("⟦TAB⟧")
        elif unicodedata.category(c) in ("Cc",) and c not in "\n\r":
            out.append(f"⟦{cp:02X}⟧")
        else:
            out.append(c)
    s = "".join(out)
    return re.sub(r" +(?=\n|$)", lambda m: "·" * len(m.group()), s) + ("…" if len(text) > limit else "")


# encoders (the Hiding tools write with these) ------------------------------------


def encode_tags(cover: str, message: str) -> str:
    """ASCII message as tag characters after the first word of the cover."""
    tags = "".join(chr(0xE0000 + ord(c)) for c in message if 0x20 <= ord(c) < 0x7F)
    i = cover.find(" ")
    return cover + tags if i < 0 else cover[:i] + tags + cover[i:]


def encode_selectors(cover: str, data: bytes, base: str = "\U0001f600") -> str:
    """Paul Butler's scheme: one variation selector per byte after a base character."""
    sel = "".join(chr(0xFE00 + b) if b < 16 else chr(0xE0100 + b - 16) for b in data)
    return cover + " " + base + sel


def encode_zero_width(cover: str, data: bytes, zero: str = "\u200b", one: str = "\u200c") -> str:
    """Binary, most significant bit first, inside the cover after its first word."""
    seq = "".join(one if b == "1" else zero for byte in data for b in format(byte, "08b"))
    i = cover.find(" ")
    return cover + seq if i < 0 else cover[:i] + seq + cover[i:]


def encode_stegcloak(cover: str, message: str) -> str:
    """A StegCloak stream without encryption: LZUTF8 (literals only, a valid
    stream), complemented, two bits per character after the mode flag, with
    the run compression of the pair U+200C, U+200D. Needs two words."""
    if " " not in cover.strip():
        raise ValueError("StegCloak needs a cover of at least two words")
    z = [chr(c) for c in STEGCLOAK]
    payload = bytes(255 - b for b in message.encode("utf-8"))
    bits = "".join(format(b, "08b") for b in payload)
    stream = z[2] + "".join(z[int(bits[i : i + 2], 2)] for i in range(0, len(bits), 2))
    shrunk = z[0] + stream.replace(z[1] * 2, z[5]).replace(z[0] * 2, z[4])
    words = cover.split(" ")
    return " ".join(words[:1] + [shrunk + words[1]] + words[2:])


def encode_snow(cover: str, data: bytes, per_line: int = 6) -> str:
    """SNOW without compression or encryption: a start tab, then three bits
    (first bit lowest) per run of 0 to 7 spaces, tabs between runs. Lines are
    added to the cover as needed."""
    bits = [int(b) for byte in data for b in format(byte, "08b")]
    bits += [0] * (-len(bits) % 3)
    groups = [bits[i] | bits[i + 1] << 1 | bits[i + 2] << 2 for i in range(0, len(bits), 3)]
    lines = cover.split("\n")
    need = -(-len(groups) // per_line)
    lines += [""] * max(0, need - len(lines))
    out = []
    for i, line in enumerate(lines):
        chunk = groups[i * per_line : (i + 1) * per_line]
        ws = "\t" if i == 0 else ""
        ws += "\t".join(" " * g for g in chunk)
        if chunk and chunk[-1] == 0:
            ws += "\t"
        out.append(line.rstrip(" \t") + ws)
    return "\n".join(out)


def homoglyph_capacity(cover: str) -> int:
    return sum(c in SUBSTITUTE for c in cover)


def encode_homoglyphs(cover: str, data: bytes) -> str:
    """One bit per substitutable Latin letter: 1 = its Cyrillic look-alike."""
    bits = [int(b) for byte in data for b in format(byte, "08b")]
    if len(bits) > homoglyph_capacity(cover):
        raise ValueError(f"the cover holds {homoglyph_capacity(cover) // 8} bytes; {len(data)} needed")
    out, k = [], 0
    for c in cover:
        if c in SUBSTITUTE and k < len(bits):
            out.append(SUBSTITUTE[c] if bits[k] else c)
            k += 1
        else:
            out.append(c)
    return "".join(out)
