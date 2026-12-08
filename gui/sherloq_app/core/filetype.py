"""MIME type of a file from its content.

``python-magic`` is used when its native libmagic library can be loaded
(usually on Linux; on Windows and macOS it needs a separate install). Without
it the type comes from the file's leading bytes, which covers every image
format Sherloq opens, and lastly from the extension."""

from __future__ import annotations

import mimetypes

try:  # python-magic raises ImportError (or OSError) when libmagic is missing
    import magic as _magic

    _magic.from_buffer(b"\xff\xd8\xff", mime=True)
except Exception:
    _magic = None

# (offset, signature, MIME type); first match wins
SIGNATURES = [
    (0, b"\xff\xd8\xff", "image/jpeg"),
    (0, b"\x89PNG\r\n\x1a\n", "image/png"),
    (0, b"GIF87a", "image/gif"),
    (0, b"GIF89a", "image/gif"),
    (0, b"BM", "image/bmp"),
    (0, b"II*\x00", "image/tiff"),
    (0, b"MM\x00*", "image/tiff"),
    (0, b"II+\x00", "image/tiff"),  # BigTIFF
    (0, b"MM\x00+", "image/tiff"),
    (0, b"\x00\x00\x00\x0cjP  \r\n\x87\n", "image/jp2"),
    (0, b"\xff\x4f\xff\x51", "image/jp2"),  # raw JPEG 2000 codestream
    (0, b"\xff\x0a", "image/jxl"),
    (0, b"\x00\x00\x00\x0cJXL \r\n\x87\n", "image/jxl"),
    (0, b"8BPS", "image/vnd.adobe.photoshop"),
    (0, b"%PDF", "application/pdf"),
    (0, b"P1", "image/x-portable-bitmap"),
    (0, b"P4", "image/x-portable-bitmap"),
    (0, b"P2", "image/x-portable-graymap"),
    (0, b"P5", "image/x-portable-graymap"),
    (0, b"P3", "image/x-portable-pixmap"),
    (0, b"P6", "image/x-portable-pixmap"),
    (0, b"\x76\x2f\x31\x01", "image/x-exr"),
    (0, b"#?RADIANCE", "image/vnd.radiance"),
    (0, b"FUJIFILMCCD-RAW", "image/x-fuji-raf"),
]

# ISO base media brands (HEIF, AVIF) found at offset 8 after "ftyp"
FTYP_BRANDS = {
    b"heic": "image/heic", b"heix": "image/heic", b"heim": "image/heic", b"heis": "image/heic",
    b"hevc": "image/heic-sequence", b"mif1": "image/heif", b"msf1": "image/heif-sequence",
    b"avif": "image/avif", b"avis": "image/avif",
    b"crx ": "image/x-canon-cr3",
}  # fmt: skip


def from_bytes(head: bytes) -> str | None:
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp":
        return FTYP_BRANDS.get(head[8:12], "video/mp4")
    for offset, sig, mime in SIGNATURES:
        if head[offset : offset + len(sig)] == sig:
            return mime
    return None


def mime_type(filename: str) -> str:
    if _magic is not None:
        try:
            return _magic.from_file(filename, mime=True)
        except Exception:
            pass
    try:
        with open(filename, "rb") as f:
            found = from_bytes(f.read(64))
        if found:
            return found
    except OSError:
        pass
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def backend() -> str:
    return "libmagic" if _magic is not None else "built-in signatures"
