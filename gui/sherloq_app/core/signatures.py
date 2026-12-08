"""File signatures ("magic numbers") for finding files hidden in other data.

Shared by LSB Extraction (is the extracted bit stream a file?) and Hidden
Data (is there a file inside or after the image's own structure?)."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Signature:
    name: str
    magic: bytes
    ext: str
    offset: int = 0  # where the magic sits inside the file
    strong: bool = True  # long or validated enough to report anywhere

    def check(self, data: bytes, pos: int) -> bool:
        """``data[pos:]`` starts a file of this type (``pos`` is where the file starts)."""
        start = pos + self.offset
        if data[start : start + len(self.magic)] != self.magic:
            return False
        extra = _VALIDATE.get(self.name)
        return extra(data, pos) if extra else True


def _riff(kind: bytes):
    return lambda d, p: d[p + 8 : p + 12] == kind


def _gzip(d, p):
    return len(d) > p + 10 and d[p + 3] < 0x20  # reserved flag bits are zero


def _mz(d, p):
    if len(d) < p + 0x40:
        return False
    off = int.from_bytes(d[p + 0x3C : p + 0x40], "little")
    return 0x40 <= off < 4096 and d[p + off : p + off + 4] == b"PE\0\0"


def _bmp(d, p):
    if len(d) < p + 26:
        return False
    size = int.from_bytes(d[p + 2 : p + 6], "little")
    header = int.from_bytes(d[p + 14 : p + 18], "little")
    return 30 < size < 1 << 31 and header in (12, 40, 52, 56, 64, 108, 124)


def _mp4(d, p):
    return d[p + 8 : p + 12] in (b"isom", b"mp41", b"mp42", b"qt  ", b"heic", b"heix", b"avif", b"M4A ", b"3gp4", b"dash", b"mif1")


def _jpeg(d, p):
    return len(d) > p + 3 and d[p + 3] in (0xE0, 0xE1, 0xE2, 0xDB, 0xEE, 0xED, 0xC0, 0xC4, 0xFE)


_VALIDATE = {
    "WAV audio": _riff(b"WAVE"),
    "AVI video": _riff(b"AVI "),
    "WebP image": _riff(b"WEBP"),
    "GZIP": _gzip,
    "Windows executable": _mz,
    "BMP image": _bmp,
    "MP4/HEIF/AVIF": _mp4,
    "JPEG image": _jpeg,
}

SIGNATURES = [
    Signature("PNG image", b"\x89PNG\r\n\x1a\n", "png"),
    Signature("JPEG image", b"\xff\xd8\xff", "jpg"),
    Signature("GIF image", b"GIF89a", "gif"),
    Signature("GIF image", b"GIF87a", "gif"),
    Signature("BMP image", b"BM", "bmp", strong=False),
    Signature("WebP image", b"RIFF", "webp"),
    Signature("TIFF image", b"II*\x00", "tif", strong=False),
    Signature("TIFF image", b"MM\x00*", "tif", strong=False),
    Signature("ZIP archive (also DOCX, XLSX, JAR, APK)", b"PK\x03\x04", "zip"),
    Signature("ZIP end of central directory", b"PK\x05\x06", "zip"),
    Signature("PDF document", b"%PDF-", "pdf"),
    Signature("GZIP", b"\x1f\x8b\x08", "gz", strong=False),
    Signature("BZIP2", b"BZh", "bz2", strong=False),
    Signature("7-Zip archive", b"7z\xbc\xaf\x27\x1c", "7z"),
    Signature("RAR archive", b"Rar!\x1a\x07", "rar"),
    Signature("XZ", b"\xfd7zXZ\x00", "xz"),
    Signature("ELF executable", b"\x7fELF", "elf"),
    Signature("Windows executable", b"MZ", "exe"),
    Signature("Java class", b"\xca\xfe\xba\xbe", "class"),
    Signature("Ogg media", b"OggS", "ogg"),
    Signature("MP3 with ID3 tag", b"ID3", "mp3", strong=False),
    Signature("FLAC audio", b"fLaC", "flac"),
    Signature("WAV audio", b"RIFF", "wav"),
    Signature("AVI video", b"RIFF", "avi"),
    Signature("MP4/HEIF/AVIF", b"ftyp", "mp4", offset=4),
    Signature("SQLite database", b"SQLite format 3\x00", "sqlite"),
    Signature("OpenSSL encrypted data", b"Salted__", "bin"),
    Signature("PGP armored block", b"-----BEGIN PGP", "asc"),
    Signature("PEM key or certificate", b"-----BEGIN ", "pem"),
]


def identify(data: bytes, pos: int = 0) -> Signature | None:
    """The signature of a file starting at ``pos``, if any."""
    for sig in SIGNATURES:
        if sig.check(data, pos):
            if sig.name == "BZIP2" and not re.match(rb"BZh[1-9]1AY&SY", data[pos : pos + 10]):
                continue
            return sig
    return None


def scan(data: bytes, start: int = 0, end: int | None = None, strong_only: bool = True) -> list[tuple[int, Signature]]:
    """Every signature found in ``data[start:end]`` as (offset, signature)."""
    end = len(data) if end is None else end
    found = []
    for sig in SIGNATURES:
        if strong_only and not sig.strong:
            continue
        i = data.find(sig.magic, start + sig.offset, end)
        while i >= 0:
            pos = i - sig.offset
            if pos >= start and sig.check(data, pos):
                found.append((pos, sig))
            i = data.find(sig.magic, i + 1, end)
    found.sort(key=lambda f: f[0])
    # one name per offset (RIFF and the two GIF signatures overlap)
    out, seen = [], set()
    for pos, sig in found:
        if pos not in seen:
            out.append((pos, sig))
            seen.add(pos)
    return out


_PRINTABLE = set(range(0x20, 0x7F)) | {9, 10, 13}


def printable_run(data: bytes, start: int = 0) -> int:
    """Length of the run of printable ASCII from ``start``."""
    n = 0
    for b in data[start:]:
        if b not in _PRINTABLE:
            break
        n += 1
    return n


def looks_like_text(data: bytes, min_len: int = 8) -> bool:
    """A printable run of ``min_len`` or more with word like content (enough
    letters and distinct characters): a dithered gradient's 'UUUU' does not count."""
    run = data[: printable_run(data)]
    if len(run) < min_len:
        return False
    letters = sum(chr(b).isalnum() or b == 0x20 for b in run)
    return len(set(run)) >= 5 and letters >= 0.6 * len(run)


def entropy(data: bytes) -> float:
    """Shannon entropy in bits per byte (8 = random, encrypted or compressed)."""
    import numpy as np

    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, np.uint8), minlength=256).astype(np.float64)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def file_end(data: bytes, pos: int, sig: Signature) -> int | None:
    """Where a file of type ``sig`` that starts at ``pos`` ends, for the
    types whose end can be found; None otherwise."""
    if sig.ext == "png":
        i = data.find(b"IEND", pos)
        return i + 8 if i >= 0 else None
    if sig.ext == "jpg":
        i = data.find(b"\xff\xd9", pos + 2)
        return i + 2 if i >= 0 else None
    if sig.ext == "zip":
        i = data.find(b"PK\x05\x06", pos)
        if i < 0 or i + 22 > len(data):
            return None
        return i + 22 + int.from_bytes(data[i + 20 : i + 22], "little")
    if sig.ext == "pdf":
        i = data.rfind(b"%%EOF", pos)
        return i + 5 if i >= 0 else None
    if sig.ext == "gif":
        return None
    if sig.ext in ("webp", "wav", "avi"):
        return pos + 8 + int.from_bytes(data[pos + 4 : pos + 8], "little")
    if sig.ext == "bmp":
        return pos + int.from_bytes(data[pos + 2 : pos + 6], "little")
    return None
