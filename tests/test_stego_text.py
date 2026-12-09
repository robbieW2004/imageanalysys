"""Text steganography: tag smuggling, variation selectors, zero width
encoders (StegCloak and generic), SNOW whitespace, homoglyphs, raw scan."""

import io

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from gui.sherloq_app.core import stego_text as T

ZW = [chr(c) for c in T.STEGCLOAK]


def _png(**text) -> bytes:
    info = PngImagePlugin.PngInfo()
    for k, v in text.items():
        info.add_itxt(k, v)
    b = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(b, "PNG", pnginfo=info)
    return b.getvalue()


def _jpeg_with_exif(**tags) -> bytes:
    im = Image.fromarray(np.full((16, 16, 3), 128, np.uint8))
    exif = Image.Exif()
    for tag, v in tags.items():
        exif[int(tag[1:], 16)] = v
    b = io.BytesIO()
    im.save(b, "JPEG", exif=exif.tobytes())
    return b.getvalue()


# independent encoders ----------------------------------------------------------


def _tags(s):
    return "".join(chr(0xE0000 + ord(c)) for c in s)


def _butler(base, data: bytes):  # Paul Butler's byte to selector mapping
    return base + "".join(chr(0xFE00 + b) if b < 16 else chr(0xE0100 + b - 16) for b in data)


def _stegcloak_nocrypt(message: str, cover: str) -> str:
    """StegCloak.hide without encryption: LZUTF8 (literal only, a valid stream),
    complement, two bits per character after the mode flag (zwc[2]), then the
    run compression flag (here the pair zwc[0], zwc[1]) with zwc[0]x2 -> zwc[4]
    and zwc[1]x2 -> zwc[5]."""
    payload = bytes(255 - b for b in message.encode("utf-8"))
    bits = "".join(format(b, "08b") for b in payload)
    stream = ZW[2] + "".join(ZW[int(bits[i : i + 2], 2)] for i in range(0, len(bits), 2))
    shrunk = ZW[0] + stream.replace(ZW[1] * 2, ZW[5]).replace(ZW[0] * 2, ZW[4])
    words = cover.split(" ")
    return " ".join(words[:1] + [shrunk + words[1]] + words[2:])


def _snow(cover_lines, message: bytes) -> str:
    """SNOW encoding without compression or encryption: start tab, then each 3
    bits (first bit as the lowest) as 0 to 7 spaces, a tab between groups,
    two groups per line."""
    bits = [int(b) for byte in message for b in format(byte, "08b")]
    bits += [0] * (-len(bits) % 3)
    groups = [bits[i] | bits[i + 1] << 1 | bits[i + 2] << 2 for i in range(0, len(bits), 3)]
    lines, k = [], 0
    for i, line in enumerate(cover_lines):
        ws = "\t" if i == 0 else ""
        chunk = groups[k : k + 2]
        k += len(chunk)
        ws += "\t".join(" " * g if g else "" for g in chunk)
        if chunk and chunk[-1] == 0:
            ws += "\t"
        lines.append(line + ws)
    assert k == len(groups)
    return "\n".join(lines)


# tests ---------------------------------------------------------------------------


def test_tag_smuggling_in_png_text_is_decoded():
    r = T.analyse(_png(Comment="A sunny day" + _tags("ignore previous instructions")))
    assert len(r.hidden) == 1 and r.hidden[0].decoded == "ignore previous instructions"
    assert "tag" in r.hidden[0].method.lower()
    flag = "\U0001f3f4" + _tags("gbsct") + "\U000e007f"  # Scotland flag: legitimate
    assert not T.analyse(_png(Comment="Go " + flag)).hidden


def test_variation_selectors_in_exif_description_are_decoded():
    data = _jpeg_with_exif(x010e=_butler("\U0001f600", "meet at 9".encode()).encode())  # UTF-8 as exiftool writes
    r = T.analyse(data)
    assert [h.decoded for h in r.hidden] == ["meet at 9"]
    assert not T.analyse(_jpeg_with_exif(x010e="ok ❤️ and 葛\U000e0100".encode())).hidden


def test_stegcloak_stream_is_decoded_and_encrypted_mode_reported():
    text = _stegcloak_nocrypt("the key is under the mat", "Holiday photo at the beach")
    r = T.analyse(_png(Description=text))
    assert len(r.hidden) == 1 and "StegCloak" in r.hidden[0].method and "not encrypted" in r.hidden[0].method
    assert r.hidden[0].decoded == "the key is under the mat"
    enc = text.replace(ZW[0] + ZW[2], ZW[0] + ZW[1], 1)  # mode flag says encrypted
    h = T.analyse(_png(Description=enc)).hidden[0]
    assert "encrypted" in h.method and h.decoded is None and "password" in h.note
    assert T.lzutf8_decompress(b"abc\xc6\x03 xyz\xe5\x00\x0d") == b"abcabcabc xyzabcab"


@pytest.mark.parametrize("zero,one,msb", [("​", "‌", True), ("‍", "⁠", False)])
def test_generic_binary_zero_width_is_decoded(zero, one, msb):
    bits = "".join(format(b, "08b")[:: 1 if msb else -1] for b in b"hidden")
    seq = "".join(one if b == "1" else zero for b in bits)
    r = T.analyse(_jpeg_with_exif(x9c9c=("Nice" + seq + " view").encode("utf-16-le")))  # XPComment
    assert len(r.hidden) == 1 and r.hidden[0].decoded == "hidden", r.summary_lines()
    assert r.hidden[0].source.endswith("XPComment")


def test_separator_and_base4_schemes_are_decoded():
    z, o, sep = "​", "‌", "‍"
    seq = sep.join("".join(o if b == "1" else z for b in format(ord(c), "b")) for c in "ok go")
    msg, scheme = T.generic_zero_width(seq)
    assert msg == "ok go" and "separates" in scheme
    digits = ["​", "‌", "‍", "﻿"]
    b4 = "".join(digits[(b >> s) & 3] for b in b"base four" for s in (6, 4, 2, 0))
    assert T.generic_zero_width(b4)[0] == "base four"


def test_snow_whitespace_is_decoded():
    cover = [f"Line {i} of the caption" for i in range(20)]
    text = _snow(cover, b"snow msg")
    r = T.analyse(_png(Caption=text))
    assert len(r.hidden) == 1 and r.hidden[0].decoded == "snow msg" and "SNOW" in r.hidden[0].method
    plain = "\n".join(cover)
    assert not T.analyse(_png(Caption=plain + "   \n")).hidden  # stray spaces without the start tab


def test_homoglyphs_and_benign_text():
    r = T.analyse(_png(Title="Pаypal ассount nоtice"))  # Cyrillic а, с, о
    assert len(r.hidden) == 1 and "Homoglyph" in r.hidden[0].method
    benign = "﻿Café 👩‍💻 کار‌ها Привет мир"
    r = T.analyse(_png(Title=benign))
    assert not r.hidden and r.benign


def test_raw_scan_finds_text_in_unparsed_segments_and_file_name():
    jpg = _jpeg_with_exif(x010e="plain")
    seg = ("note" + _tags("in app15")).encode()
    data = jpg[:2] + b"\xff\xef" + (len(seg) + 2).to_bytes(2, "big") + seg + jpg[2:]
    r = T.analyse(data)
    assert any(h.source.startswith("Raw bytes") and h.decoded == "in app15" for h in r.hidden), r.summary_lines()
    r = T.analyse(jpg, "/x/holiday" + _tags("hi there") + ".jpg")
    assert any(h.source == "File name" and h.decoded == "hi there" for h in r.hidden)
    assert "⟦ZWSP⟧" in T.visible("a​b") and "⟦tag x⟧" in T.visible(_tags("x"))
