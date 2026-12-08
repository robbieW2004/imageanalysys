"""Encoder signatures: which software wrote this JPEG last?

Every JPEG encoder makes choices the decoder never needs to agree on:
quantization tables, whether Huffman tables are the standard ones from the
JPEG specification (Annex K) or optimized for the image, baseline or
progressive coding, chroma subsampling, restart intervals, and which
application segments it writes in which order. Together they identify the
last program that saved the file far better than the editable EXIF
"Software" tag. A file claimed to be "straight from the camera" but written
with libjpeg's tables, optimized Huffman codes and a JFIF header was re-saved.

This module parses the marker structure (no decoding), describes what the
choices usually mean, and matches the signature against a library that the
user grows from reference files of known origin (photos taken with their own
phone, uploaded and downloaded again through a given platform, and so on),
since platforms change their settings over time.

No Qt dependency.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

from gui.sherloq_app.core.jpeg import ZIG_ZAG, ijg_quality_from_tables

# Standard Huffman table code length counts, JPEG specification Annex K.3
# (the tables libjpeg writes unless asked to optimize).
STANDARD_HUFFMAN_BITS = {
    (0, 0): (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0),  # DC luminance
    (0, 1): (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0),  # DC chrominance
    (1, 0): (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D),  # AC luminance
    (1, 1): (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77),  # AC chrominance
}

SOF_NAMES = {
    0xC0: "baseline",
    0xC1: "extended sequential",
    0xC2: "progressive",
    0xC3: "lossless",
    0xC9: "extended sequential, arithmetic",
    0xCA: "progressive, arithmetic",
}


@dataclass
class Segment:
    marker: int
    offset: int
    length: int
    label: str


@dataclass
class Signature:
    quant_tables: list[list[int]] = field(default_factory=list)  # natural order, 64 values each
    huffman: str = "none"  # "standard", "optimized", "mixed" or "none"
    huffman_bits: list[list[int]] = field(default_factory=list)
    coding: str = ""
    subsampling: str = ""
    components: int = 0
    restart_interval: int = 0
    app_order: list[str] = field(default_factory=list)  # e.g. ["APP1:Exif", "APP2:ICC"]
    comment: str = ""
    trailer_bytes: int = 0  # data after the end of image marker
    width: int = 0
    height: int = 0

    def key(self) -> str:
        """Hash of the encoder choices (not the image content or size)."""
        core = {
            "q": self.quant_tables,
            "h": self.huffman,
            "c": self.coding,
            "s": self.subsampling,
            "r": self.restart_interval,
            "a": self.app_order,
        }
        return hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


def _app_label(n: int, payload: bytes) -> str:
    ident = payload.split(b"\x00", 1)[0][:32]
    text = ident.decode("latin-1", "replace")
    if n == 1 and payload.startswith(b"Exif"):
        return "APP1:Exif"
    if n == 1 and payload.startswith(b"http://ns.adobe.com/xap/1.0/"):
        return "APP1:XMP"
    if n == 1 and payload.startswith(b"http://ns.adobe.com/xmp/extension/"):
        return "APP1:XMP extension"
    if n == 2 and payload.startswith(b"ICC_PROFILE"):
        return "APP2:ICC"
    if n == 2 and payload.startswith(b"MPF"):
        return "APP2:MPF"
    if n == 12 and payload.startswith(b"Ducky"):
        return "APP12:Ducky"
    if n == 13 and payload.startswith(b"Photoshop 3.0"):
        return "APP13:Photoshop"
    if n == 14 and payload.startswith(b"Adobe"):
        return "APP14:Adobe"
    if n == 0 and payload.startswith(b"JFIF"):
        return "APP0:JFIF"
    if n == 0 and payload.startswith(b"JFXX"):
        return "APP0:JFXX"
    clean = "".join(ch for ch in text if ch.isprintable())
    return f"APP{n}:{clean}" if clean else f"APP{n}"


def parse(data: bytes) -> tuple[Signature, list[Segment]]:
    """Walk the marker segments of a JPEG file (up to the first end of image)."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("not a JPEG file (no SOI marker)")
    sig = Signature()
    segments = [Segment(0xD8, 0, 2, "SOI")]
    tables: dict[int, list[int]] = {}
    huff: dict[tuple[int, int], tuple[int, ...]] = {}
    sampling = []
    pos = 2
    n = len(data)
    while pos < n:
        if data[pos] != 0xFF:
            raise ValueError(f"corrupt marker at offset {pos}")
        while pos < n and data[pos] == 0xFF:  # fill bytes
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:
            segments.append(Segment(marker, pos - 2, 2, "EOI"))
            sig.trailer_bytes = n - pos
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if pos + 2 > n:
            break
        length = int.from_bytes(data[pos : pos + 2], "big")
        payload = data[pos + 2 : pos + length]
        start = pos - 2
        label = f"0x{marker:02X}"
        if 0xE0 <= marker <= 0xEF:
            label = _app_label(marker - 0xE0, payload)
            sig.app_order.append(label)
        elif marker == 0xDB:
            label = "DQT"
            i = 0
            while i < len(payload):
                pq, tq = payload[i] >> 4, payload[i] & 15
                size = 128 if pq else 64
                vals = payload[i + 1 : i + 1 + size]
                zz = [int.from_bytes(vals[2 * k : 2 * k + 2], "big") for k in range(64)] if pq else list(vals)
                natural = np.zeros((8, 8), int)
                for k, (r, c) in enumerate(ZIG_ZAG):
                    natural[r, c] = zz[k]
                tables[tq] = natural.ravel().tolist()
                i += 1 + size
        elif marker == 0xC4:
            label = "DHT"
            i = 0
            while i + 17 <= len(payload):
                tc, th = payload[i] >> 4, payload[i] & 15
                bits = tuple(payload[i + 1 : i + 17])
                huff[(tc, th)] = bits
                i += 17 + sum(bits)
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # start of frame
            label = "SOF"
            sig.coding = SOF_NAMES.get(marker, f"SOF 0x{marker:02X}")
            sig.height = int.from_bytes(payload[1:3], "big")
            sig.width = int.from_bytes(payload[3:5], "big")
            sig.components = payload[5]
            for k in range(sig.components):
                hv = payload[6 + 3 * k + 1]
                sampling.append((hv >> 4, hv & 15))
        elif marker == 0xDD:
            label = "DRI"
            sig.restart_interval = int.from_bytes(payload[:2], "big")
        elif marker == 0xFE:
            label = "COM"
            sig.comment = payload.decode("latin-1", "replace").strip("\x00 ")
        elif marker == 0xDA:
            label = "SOS"
            segments.append(Segment(marker, start, length + 2, label))
            pos += length
            # skip entropy coded data: up to the next marker that is not RSTn or stuffing
            while pos < n - 1:
                if data[pos] == 0xFF and data[pos + 1] != 0x00 and not 0xD0 <= data[pos + 1] <= 0xD7:
                    break
                pos += 1
            continue
        segments.append(Segment(marker, start, length + 2, label))
        pos += length
    sig.quant_tables = [tables[k] for k in sorted(tables)]
    sig.huffman_bits = [list(huff[k]) for k in sorted(huff)]
    if huff:
        std = [huff[k] == STANDARD_HUFFMAN_BITS.get(k) for k in huff]
        sig.huffman = "standard" if all(std) else "optimized" if not any(std) else "mixed"
    if sampling:
        sig.subsampling = _subsampling(sampling)
    return sig, segments


def _subsampling(sampling: list[tuple[int, int]]) -> str:
    if len(sampling) == 1:
        return "grayscale"
    (h0, v0), rest = sampling[0], sampling[1:]
    if any(s != rest[0] for s in rest):
        return "unusual"
    h1, v1 = rest[0]
    ratio = (h0 // max(h1, 1), v0 // max(v1, 1))
    return {(1, 1): "4:4:4", (2, 1): "4:2:2", (2, 2): "4:2:0", (1, 2): "4:4:0", (4, 1): "4:1:1"}.get(ratio, f"{h0}x{v0}")


def read(path: str) -> tuple[Signature, list[Segment]]:
    with open(path, "rb") as f:
        return parse(f.read())


# Interpretation ---------------------------------------------------------------


@dataclass
class Observation:
    text: str
    meaning: str


def describe(sig: Signature) -> list[Observation]:
    out = []
    if sig.quant_tables:
        q, err = ijg_quality_from_tables(
            np.array(sig.quant_tables[0]).reshape(8, 8),
            np.array(sig.quant_tables[1]).reshape(8, 8) if len(sig.quant_tables) > 1 else None,
        )
        if err == 0:
            out.append(Observation(
                f"Quantization tables are libjpeg's standard tables at quality {q}.",
                "Written by a libjpeg based encoder (OpenCV, Pillow, GIMP, ImageMagick and many apps); "
                "camera firmware usually uses its own tables.",
            ))
        else:
            out.append(Observation(
                f"Custom quantization tables (closest libjpeg quality {q}, mean deviation {err:.1f}).",
                "Typical of camera firmware and of some editors; compare with reference files from the claimed source.",
            ))
    if sig.huffman == "standard":
        out.append(Observation("Huffman tables are the standard ones (JPEG Annex K).",
                               "The encoder did not optimize entropy coding: the default of libjpeg and of many cameras."))
    elif sig.huffman == "optimized":
        out.append(Observation("Huffman tables are optimized for this image.",
                               "Typical of editors, optimizers and web platforms; some phones do it too, "
                               "so compare with a reference file from the claimed device."))
    if sig.coding == "progressive":
        out.append(Observation("Progressive coding.", "Usually chosen by web tools and platforms, not by cameras."))
    if sig.subsampling:
        out.append(Observation(f"Chroma subsampling {sig.subsampling}.",
                               "4:2:0 and 4:2:2 are common in cameras; 4:4:4 suggests a high quality export from an editor."))
    if sig.app_order:
        first = sig.app_order[0]
        if first == "APP1:Exif" and "APP0:JFIF" not in sig.app_order:
            meaning = "Layout typical of cameras and phones (Exif first, no JFIF header)."
        elif first == "APP0:JFIF":
            meaning = "JFIF header first: typical of software that re-encoded the image."
        else:
            meaning = "Unusual segment order."
        out.append(Observation("Segments: " + ", ".join(sig.app_order) + ".", meaning))
    else:
        out.append(Observation("No application segments.", "Metadata was stripped or never written; common after uploads to platforms."))
    if "APP13:Photoshop" in sig.app_order or "APP14:Adobe" in sig.app_order:
        out.append(Observation("Adobe segments present.", "Saved by Adobe software or a tool that copies its segments."))
    if "APP12:Ducky" in sig.app_order:
        out.append(Observation("Ducky segment present.", "Written by Photoshop's Save for Web export."))
    if sig.restart_interval:
        out.append(Observation(f"Restart interval {sig.restart_interval}.", "Some camera and phone encoders use restart markers."))
    if sig.comment:
        out.append(Observation(f"Comment: {sig.comment[:120]!r}.", "Free text that the writing program chose to add."))
    if sig.trailer_bytes > 0:
        out.append(Observation(f"{sig.trailer_bytes} bytes after the end of image marker.",
                               "Appended data: a second image (phones store depth or HDR images this way), or something hidden."))
    return out


# Reference library ---------------------------------------------------------------


@dataclass
class Reference:
    label: str
    signature: dict
    source: str = ""

    @property
    def sig(self) -> Signature:
        return Signature(**self.signature)


def default_library_path() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "sherloq", "encoder_signatures.json")


def load_library(path: str | None = None) -> list[Reference]:
    path = path or default_library_path()
    try:
        with open(path) as f:
            return [Reference(**r) for r in json.load(f)]
    except (OSError, ValueError, TypeError):
        return []


def save_library(refs: list[Reference], path: str | None = None) -> None:
    path = path or default_library_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(r) for r in refs], f, indent=1)


def add_reference(label: str, file_path: str, path: str | None = None) -> Reference:
    sig, _ = read(file_path)
    refs = load_library(path)
    ref = Reference(label, asdict(sig), os.path.basename(file_path))
    refs.append(ref)
    save_library(refs, path)
    return ref


@dataclass
class Match:
    label: str
    score: float  # 0 to 1
    same: list[str]
    different: list[str]
    source: str = ""


def compare(a: Signature, b: Signature) -> tuple[float, list[str], list[str]]:
    """Weighted agreement of encoder choices; quantization tables weigh most."""
    checks = [
        ("quantization tables", a.quant_tables == b.quant_tables, 4.0),
        # optimized tables depend on the image content, so only the kind is comparable
        ("Huffman tables", a.huffman == b.huffman, 1.0),
        ("coding", a.coding == b.coding, 1.0),
        ("chroma subsampling", a.subsampling == b.subsampling, 1.0),
        ("segment layout", a.app_order == b.app_order, 1.5),
        ("restart interval", a.restart_interval == b.restart_interval, 0.5),
    ]
    total = sum(w for _, _, w in checks)
    score = sum(w for _, ok, w in checks if ok) / total
    same = [name for name, ok, _ in checks if ok]
    diff = [name for name, ok, _ in checks if not ok]
    return score, same, diff


def match(sig: Signature, refs: list[Reference]) -> list[Match]:
    out = []
    for r in refs:
        score, same, diff = compare(sig, r.sig)
        out.append(Match(r.label, score, same, diff, r.source))
    out.sort(key=lambda m: -m.score)
    return out
