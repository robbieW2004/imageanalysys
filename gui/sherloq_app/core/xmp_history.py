"""XMP edit history: what editing software wrote about itself into the file.

Adobe's Extensible Metadata Platform (XMP) is an RDF/XML packet that editors
carry along and extend at every save. Besides descriptive fields it holds a
record of the document's life:

* ``xmp:CreatorTool``, ``xmp:CreateDate``, ``xmp:ModifyDate`` and
  ``xmp:MetadataDate``: the first tool and the dates of the last changes
* ``xmpMM:History``: one ``stEvt`` entry per save, conversion or derivation,
  with the software, the time and *which parts changed* (``/metadata`` for a
  caption or keyword edit, ``/`` or ``/content`` when the pixels were saved)
* ``xmpMM:DocumentID``, ``OriginalDocumentID`` and ``DerivedFrom``: whether
  this file was saved as or exported from another document
* ``photoshop:DocumentAncestors``: the document IDs of every file whose
  content was pasted or placed into this one, inherited through later saves
* ``xmpMM:Ingredients`` and ``xmpMM:Pantry``: placed documents with their own
  metadata (camera, dates)
* ``photoshop:History``: Photoshop's optional text history log, which names
  every tool used (clone stamp, healing brush, paste, transform...)
* ``crs:*`` (Camera Raw and Lightroom): crop, spot healing and clone areas
  with their positions, and local brush, gradient and mask corrections
* ``Iptc4xmpExt:DigitalSourceType``: the IPTC source type, which generators
  and editors set to ``trainedAlgorithmicMedia`` and related values for AI
  content
* ``tiff:Make``/``Model`` and ``exif:DateTimeOriginal`` copies of the camera
  data, which must agree with the EXIF they were copied from

Packets are read from JPEG APP1 (including the extended XMP split over
several segments), PNG iTXt, WebP ``XMP`` chunks and, for any other format
(TIFF, PSD, HEIF), by searching the bytes for ``<x:xmpmeta``. Every packet
found is reported: a second packet from another document is itself a trace.

XMP is written by the editor and removed by many tools, so its absence proves
nothing; what it does record was put there by the software that touched the
file, and is only false if someone forged it.

No Qt dependency.
"""

from __future__ import annotations

import io
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
XML_NS = "http://www.w3.org/XML/1998/namespace"

# canonical prefixes; files may use others (``xap`` for ``xmp``)
PREFIXES = {
    "http://ns.adobe.com/xap/1.0/": "xmp",
    "http://ns.adobe.com/xap/1.0/mm/": "xmpMM",
    "http://ns.adobe.com/xap/1.0/sType/ResourceEvent#": "stEvt",
    "http://ns.adobe.com/xap/1.0/sType/ResourceRef#": "stRef",
    "http://ns.adobe.com/xap/1.0/rights/": "xmpRights",
    "http://ns.adobe.com/xmp/note/": "xmpNote",
    "http://ns.adobe.com/photoshop/1.0/": "photoshop",
    "http://ns.adobe.com/camera-raw-settings/1.0/": "crs",
    "http://ns.adobe.com/tiff/1.0/": "tiff",
    "http://ns.adobe.com/exif/1.0/": "exif",
    "http://ns.adobe.com/exif/1.0/aux/": "aux",
    "http://cipa.jp/exif/1.0/": "exifEX",
    "http://purl.org/dc/elements/1.1/": "dc",
    "http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/": "Iptc4xmpCore",
    "http://iptc.org/std/Iptc4xmpExt/2008-02-29/": "Iptc4xmpExt",
    "http://ns.adobe.com/lightroom/1.0/": "lr",
    "http://www.gimp.org/xmp/": "GIMP",
    "http://ns.google.com/photos/1.0/camera/": "GCamera",
    "http://ns.google.com/photos/1.0/image/": "GImage",
    "http://ns.google.com/photos/1.0/depthmap/": "GDepth",
    "http://ns.google.com/photos/1.0/panorama/": "GPano",
}

JPEG_STD = b"http://ns.adobe.com/xap/1.0/\x00"
JPEG_EXT = b"http://ns.adobe.com/xmp/extension/\x00"

# severities, most serious first
GENERATED, COMPOSITE, EDITED, INCONSISTENT, METADATA, INFO = (
    "generated", "composite", "edited", "inconsistent", "metadata only", "info",
)  # fmt: skip
SEVERITY_ORDER = (GENERATED, COMPOSITE, INCONSISTENT, EDITED, METADATA, INFO)

AI_TYPES = {"trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia", "compositeSynthetic"}
GENERATORS = (
    "firefly", "midjourney", "dall-e", "dall·e", "stable diffusion", "stablediffusion", "comfyui",
    "automatic1111", "made with google ai", "imagen", "bing image creator", "leonardo.ai", "ideogram",
    "novelai", "invokeai", "flux.1",
)  # fmt: skip
EDITOR_WORDS = (
    "photoshop", "lightroom", "camera raw", "gimp", "affinity", "pixelmator", "capture one", "luminar",
    "snapseed", "photopea", "paint.net", "darktable", "rawtherapee", "acdsee", "photoscape", "canva",
    "picsart", "facetune", "fotor", "dxo", "on1", "corel", "paintshop", "krita",
)  # fmt: skip
VIEWER_WORDS = (
    "photo viewer", "windows photo", "photo gallery", "picasa", "shotwell", "digikam", "xnview", "irfanview",
    "faststone", "exiftool", "photo mechanic", "bridge", "windows live",
)  # fmt: skip
# words of Photoshop's text history log that mean pixels were replaced or moved in
CONTENT_TOOLS = (
    "clone stamp", "healing brush", "spot healing", "patch", "content-aware", "content aware", "paste",
    "place", "generative fill", "generative expand", "remove tool", "liquify", "puppet warp", "free transform",
    "transform", "eraser", "replace color", "new layer", "duplicate layer", "merge", "flatten",
)  # fmt: skip
RAW_MIME = re.compile(r"image/x-[\w-]*raw|image/x-(?:canon|nikon|sony|fuji|olympus|panasonic|pentax|adobe-dng)|image/dng", re.I)
PSD_MIME = ("application/vnd.adobe.photoshop", "image/vnd.adobe.photoshop", "image/x-photoshop", "application/photoshop")


# packets ---------------------------------------------------------------------


@dataclass
class Packet:
    source: str
    offset: int
    text: str
    props: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def document_id(self) -> str | None:
        v = self.props.get("xmpMM:DocumentID")
        return v if isinstance(v, str) else None


def _jpeg_segments(data: bytes):
    i = 2
    n = len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xD9:
            return
        length = struct.unpack(">H", data[i + 2 : i + 4])[0]
        yield marker, i + 4, data[i + 4 : i + 2 + length]
        if marker == 0xDA:
            return
        i += 2 + length


def _jpeg_packets(data: bytes) -> tuple[list[Packet], list[tuple[int, int]], dict]:
    out, spans, ext = [], [], {}
    for marker, start, payload in _jpeg_segments(data):
        if marker != 0xE1:
            continue
        if payload.startswith(JPEG_STD):
            body = payload[len(JPEG_STD) :]
            out.append(Packet("JPEG APP1", start, body.decode("utf-8", "replace")))
            spans.append((start, start + len(payload)))
        elif payload.startswith(JPEG_EXT) and len(payload) >= len(JPEG_EXT) + 40:
            p = payload[len(JPEG_EXT) :]
            guid = p[:32].decode("ascii", "replace")
            full, off = struct.unpack(">II", p[32:40])
            e = ext.setdefault(guid, {"size": full, "parts": {}, "offset": start})
            e["parts"][off] = p[40:]
            spans.append((start, start + len(payload)))
    return out, spans, ext


def _assemble_extended(ext: dict) -> list[Packet]:
    out = []
    for guid, e in ext.items():
        buf = bytearray(e["size"])
        got = 0
        for off, chunk in sorted(e["parts"].items()):
            buf[off : off + len(chunk)] = chunk[: max(0, e["size"] - off)]
            got += len(chunk)
        pk = Packet(f"JPEG extended XMP {guid}", e["offset"], bytes(buf).decode("utf-8", "replace"))
        if got < e["size"]:
            pk.error = f"incomplete: {got} of {e['size']} bytes"
        out.append(pk)
    return out


def _png_packets(data: bytes) -> tuple[list[Packet], list[tuple[int, int]]]:
    out, spans = [], []
    i = 8
    while i + 12 <= len(data):
        n, typ = struct.unpack(">I4s", data[i : i + 8])
        body = data[i + 8 : i + 8 + n]
        if typ == b"iTXt" and body.startswith(b"XML:com.adobe.xmp\x00"):
            rest = body[len(b"XML:com.adobe.xmp\x00") :]
            comp = rest[0] if rest else 0
            rest = rest[2:]
            rest = rest[rest.index(b"\x00") + 1 :]  # language tag
            rest = rest[rest.index(b"\x00") + 1 :]  # translated keyword
            try:
                text = (zlib.decompress(rest) if comp else rest).decode("utf-8", "replace")
                out.append(Packet("PNG iTXt", i, text))
            except zlib.error as e:
                out.append(Packet("PNG iTXt", i, "", error=f"compressed text unreadable: {e}"))
            spans.append((i, i + 12 + n))
        if typ == b"IEND":
            break
        i += 12 + n
    return out, spans


def _webp_packets(data: bytes) -> tuple[list[Packet], list[tuple[int, int]]]:
    out, spans = [], []
    i = 12
    while i + 8 <= len(data):
        typ, n = data[i : i + 4], struct.unpack("<I", data[i + 4 : i + 8])[0]
        if typ == b"XMP ":
            out.append(Packet("WebP XMP chunk", i, data[i + 8 : i + 8 + n].decode("utf-8", "replace")))
            spans.append((i, i + 8 + n))
        i += 8 + n + (n & 1)
    return out, spans


RAW_START = re.compile(rb"<\w{1,8}:x[am]pmeta\b")
RAW_END = re.compile(rb"</\w{1,8}:x[am]pmeta>")


def _raw_packets(data: bytes, spans: list[tuple[int, int]]) -> list[Packet]:
    out = []
    for m in RAW_START.finditer(data):
        s = m.start()
        if any(a <= s < b for a, b in spans):
            continue
        e = RAW_END.search(data, s)
        if e is None:
            continue
        out.append(Packet("embedded", s, data[s : e.end()].decode("utf-8", "replace")))
        spans.append((s, e.end()))
    return out


def find_packets(data: bytes) -> list[Packet]:
    """Every XMP packet in the file, the main one first, each parsed."""
    packets: list[Packet] = []
    spans: list[tuple[int, int]] = []
    if data.startswith(b"\xff\xd8"):
        std, spans, ext = _jpeg_packets(data)
        extended = _assemble_extended(ext)
        packets += std
        main_ext = None
        if std:
            parse(std[0])
            want = std[0].props.get("xmpNote:HasExtendedXMP")
            main_ext = next((p for p in extended if want and p.source.endswith(str(want))), None)
            if main_ext is None and len(extended) == 1:
                main_ext = extended[0]
        for p in extended:
            parse(p)
            if p is main_ext and not p.error:
                for k, v in p.props.items():  # the extended part belongs to the main packet
                    std[0].props.setdefault(k, v)
                std[0].source += " + extended"
            else:
                packets.append(p)
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        packets, spans = _png_packets(data)
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        packets, spans = _webp_packets(data)
    packets += _raw_packets(data, spans)
    for p in packets:
        if not p.props and not p.error:
            parse(p)
    return packets


# RDF -------------------------------------------------------------------------


def _qname(tag: str, prefixes: dict) -> str:
    if tag.startswith("{"):
        uri, local = tag[1:].split("}", 1)
        if uri == XML_NS:
            return "xml:" + local
        return f"{prefixes.get(uri, uri)}:{local}"
    return tag


def _value(el, prefixes):
    """An RDF property element as a string, a list (Seq, Bag, Alt) or a dict (struct)."""
    res = el.get(f"{{{RDF}}}resource")
    if res is not None:
        return res
    kids = list(el)
    for k in kids:
        if k.tag in (f"{{{RDF}}}Seq", f"{{{RDF}}}Bag", f"{{{RDF}}}Alt"):
            return [_value(li, prefixes) for li in k if li.tag == f"{{{RDF}}}li"]
    if el.get(f"{{{RDF}}}parseType") == "Resource":
        return _struct(el, prefixes)
    for k in kids:
        if k.tag == f"{{{RDF}}}Description":
            return _struct(k, prefixes)
    attrs = {a: v for a, v in el.attrib.items() if not a.startswith(f"{{{RDF}}}") and not a.startswith(f"{{{XML_NS}}}")}
    if attrs or kids:
        return _struct(el, prefixes)
    return (el.text or "").strip()


def _struct(el, prefixes) -> dict:
    out = {}
    for a, v in el.attrib.items():
        if a.startswith(f"{{{RDF}}}") or a.startswith(f"{{{XML_NS}}}"):
            continue
        out[_qname(a, prefixes)] = v
    for k in el:
        if k.tag.startswith(f"{{{RDF}}}"):
            continue
        out[_qname(k.tag, prefixes)] = _value(k, prefixes)
    return out


def parse(pk: Packet) -> Packet:
    text = pk.text
    m = re.search(r"<(\w+):x[am]pmeta\b", text)
    if m:
        close = text.rfind(f"</{m.group(1)}:x")
        end = text.find(">", close) + 1 if close > 0 else -1
    else:
        m = re.search(r"<rdf:RDF\b", text)
        close = text.rfind("</rdf:RDF>")
        end = close + 10 if close > 0 else -1
    if m is None or end <= m.start():
        pk.error = pk.error or "no xmpmeta element"
        return pk
    body = text[m.start() : end]
    prefixes = dict(PREFIXES)
    seen: dict = {}
    try:
        for ev, (pre, uri) in ET.iterparse(io.StringIO(body), events=("start-ns",)):
            seen.setdefault(uri, pre)
        root = ET.fromstring(body)
    except ET.ParseError as e:
        pk.error = f"XML error: {e}"
        return pk
    for uri, pre in seen.items():
        prefixes.setdefault(uri, pre)
    props: dict = {}
    for d in root.iter(f"{{{RDF}}}Description"):
        parent_ok = True
        # only top level descriptions (children of rdf:RDF); nested ones are struct values
        for rdf in root.iter(f"{{{RDF}}}RDF"):
            parent_ok = d in list(rdf)
            if parent_ok:
                break
        if parent_ok:
            for k, v in _struct(d, prefixes).items():
                props.setdefault(k, v)
    pk.props = props
    return pk


# findings --------------------------------------------------------------------


@dataclass
class Event:
    action: str
    when: str | None
    agent: str | None
    changed: str | None
    parameters: str | None = None

    @property
    def scope(self) -> str:
        """'metadata' when only metadata changed, 'content' when the image was saved, '' if not stated."""
        if not self.changed:
            return ""
        parts = [p.strip() for p in self.changed.split(";") if p.strip()]
        if parts and all(p.startswith("/metadata") for p in parts):
            return "metadata"
        return "content"


@dataclass
class Spot:
    x: float  # 0..1 of the uncropped image
    y: float
    radius: float | None
    kind: str  # heal, clone, remove, brush, gradient, mask
    source: tuple[float, float] | None = None


@dataclass
class Finding:
    severity: str
    title: str
    detail: str


@dataclass
class XMPReport:
    packets: list[Packet] = field(default_factory=list)
    creator_tool: str | None = None
    dates: dict = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    ancestors: list[str] = field(default_factory=list)
    ingredients: list[dict] = field(default_factory=list)
    ps_history: list[str] = field(default_factory=list)
    spots: list[Spot] = field(default_factory=list)
    crop: tuple[float, float, float, float, float] | None = None  # left, top, right, bottom, angle
    source_type: str | None = None
    findings: list[Finding] = field(default_factory=list)

    @property
    def main(self) -> Packet | None:
        return self.packets[0] if self.packets else None

    @property
    def severity(self) -> str | None:
        found = {f.severity for f in self.findings}
        return next((s for s in SEVERITY_ORDER if s in found), None)

    def add(self, severity, title, detail):
        self.findings.append(Finding(severity, title, detail))

    def to_spots_px(self, w: int, h: int) -> list[tuple[int, int, int, Spot]]:
        """Spot positions in pixels of the image as saved (after the crop, ignoring its angle)."""
        l, t, r, b = (0.0, 0.0, 1.0, 1.0) if self.crop is None else self.crop[:4]
        sw, sh = max(r - l, 1e-6), max(b - t, 1e-6)
        out = []
        for s in self.spots:
            x, y = (s.x - l) / sw * w, (s.y - t) / sh * h
            rad = int(max(3, (s.radius or 0.01) * max(w / sw, h / sh) * 0.5)) if s.radius else 6
            out.append((int(round(x)), int(round(y)), rad, s))
        return out


def _s(v) -> str | None:
    if isinstance(v, str):
        return v or None
    if isinstance(v, list) and v and isinstance(v[0], str):
        return v[0]
    return None


def _date(text: str | None) -> datetime | None:
    """XMP or EXIF date as naive local time (the offset is dropped: EXIF has none)."""
    if not text:
        return None
    t = text.strip().replace("Z", "")
    t = re.sub(r"[+-]\d\d:\d\d$", "", t)
    t = re.sub(r"\.\d+", "", t)
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y:%m:%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(t, fmt)
        except ValueError:
            pass
    return None


def _events(props: dict) -> list[Event]:
    hist = props.get("xmpMM:History")
    out = []
    if isinstance(hist, list):
        for li in hist:
            if isinstance(li, dict):
                out.append(Event(
                    li.get("stEvt:action", "?"), _s(li.get("stEvt:when")), _s(li.get("stEvt:softwareAgent")),
                    _s(li.get("stEvt:changed")), _s(li.get("stEvt:parameters")),
                ))  # fmt: skip
            elif isinstance(li, str) and li:
                out.append(Event(li, None, None, None))  # very old free text history
    return out


_NUM = r"(-?\d+(?:\.\d+)?)"


def _retouch_info(items) -> list[Spot]:
    """Old Camera Raw spot format: 'centerX = 0.5, centerY = 0.4, radius = 0.02, ..., spotType = heal'."""
    out = []
    for s in items if isinstance(items, list) else []:
        if not isinstance(s, str):
            continue
        kv = dict(re.findall(r"(\w+)\s*=\s*([^,]+)", s))
        try:
            x, y = float(kv["centerX"]), float(kv["centerY"])
        except (KeyError, ValueError):
            continue
        r = float(kv["radius"]) if re.fullmatch(_NUM, kv.get("radius", "").strip()) else None
        src = None
        if "sourceX" in kv and "sourceY" in kv:
            try:
                src = (float(kv["sourceX"]), float(kv["sourceY"]))
            except ValueError:
                pass
        out.append(Spot(x, y, r, kv.get("spotType", "heal").strip(), src))
    return out


def _points(node, acc: list):
    """Every position stored anywhere in a Camera Raw correction: CenterX/CenterY, X/Y pairs and brush dabs."""
    if isinstance(node, dict):
        keys = {k.split(":")[-1]: v for k, v in node.items()}
        for kx, ky in (("CenterX", "CenterY"), ("X", "Y"), ("SourceX", None)):
            if kx in keys and (ky is None or ky in keys):
                try:
                    if ky is None:
                        continue
                    acc.append(("p", float(keys[kx]), float(keys[ky]), keys.get("Radius")))
                except (TypeError, ValueError):
                    pass
        for v in node.values():
            _points(v, acc)
    elif isinstance(node, list):
        for v in node:
            _points(v, acc)
    elif isinstance(node, str):
        for m in re.finditer(r"\bd\s+" + _NUM + r"\s*,?\s*" + _NUM, node):  # brush dab "d x y"
            acc.append(("d", float(m.group(1)), float(m.group(2)), None))


def _areas(items, kind: str) -> list[Spot]:
    out = []
    for area in items if isinstance(items, list) else []:
        acc: list = []
        _points(area, acc)
        if not acc:
            continue
        xs = [a[1] for a in acc]
        ys = [a[2] for a in acc]
        try:
            r = float(next(a[3] for a in acc if a[3] is not None))
        except (StopIteration, TypeError, ValueError):
            r = None
        if r is None and len(acc) > 1:
            r = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 or None
        sub = kind
        if isinstance(area, dict):
            st = next((v for k, v in area.items() if k.endswith("SpotType") and isinstance(v, str)), None)
            sub = st or kind
        out.append(Spot(sum(xs) / len(xs), sum(ys) / len(ys), r, sub))
    return out


def _flat_strings(node) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        return [s for v in node for s in _flat_strings(v)]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _flat_strings(v)]
    return []


def _id_kind(i: str) -> str:
    low = i.lower()
    if low.startswith(("xmp.did:", "adobe:docid:", "uuid:", "xmp.iid:")):
        return "Adobe document"
    if re.fullmatch(r"[0-9a-f]{32}", low):
        return "camera or other software"
    return "other"


def analyse(data: bytes, exif: dict | None = None) -> XMPReport:
    """Read every XMP packet of a file and list what the editing history says.

    ``exif`` takes the facts of ``history.file_facts`` (make, model,
    datetime_original) to cross check the XMP copies of them."""
    rep = XMPReport(packets=find_packets(data))
    exif = exif or {}
    if not rep.packets:
        return rep
    p = rep.main.props
    tool = _s(p.get("xmp:CreatorTool"))
    rep.creator_tool = tool
    for k in ("xmp:CreateDate", "xmp:ModifyDate", "xmp:MetadataDate", "photoshop:DateCreated", "exif:DateTimeOriginal"):
        if _s(p.get(k)):
            rep.dates[k] = _s(p.get(k))
    rep.events = _events(p)
    doc = _s(p.get("xmpMM:DocumentID"))
    orig = _s(p.get("xmpMM:OriginalDocumentID"))
    own = {i for i in (doc, orig) if i}
    der = p.get("xmpMM:DerivedFrom")
    if isinstance(der, dict):  # Save As records the document saved from as an ancestor too
        own |= {v for k, v in der.items() if k in ("stRef:documentID", "stRef:originalDocumentID") and isinstance(v, str)}

    # 1. generated content ----------------------------------------------------------
    st = _s(p.get("Iptc4xmpExt:DigitalSourceType"))
    if st:
        rep.source_type = st.rstrip("/").rsplit("/", 1)[-1]
        from gui.sherloq_app.core.c2pa import AI_SOURCE_TYPES

        meaning = AI_SOURCE_TYPES.get(rep.source_type, "unknown type")
        rep.add(GENERATED if rep.source_type in AI_TYPES else INFO, "IPTC digital source type",
                f"{rep.source_type}: {meaning}.")
    ai_fields = {k: _s(v) or str(v) for k, v in p.items() if k.startswith("Iptc4xmpExt:AI")}
    for k, v in ai_fields.items():
        rep.add(GENERATED, "IPTC AI field", f"{k.split(':')[1]} = {v[:200]}")
    tools_text = [t for t in [tool, _s(p.get("photoshop:Credit")), _s(p.get("xmp:Label"))] + [e.agent for e in rep.events] if t]
    gen = sorted({g for t in tools_text for g in GENERATORS if g in t.lower()})
    if gen:
        rep.add(GENERATED, "Generator named", "The software fields name " + ", ".join(gen) + ".")

    # 2. compositing --------------------------------------------------------------------
    anc = p.get("photoshop:DocumentAncestors")
    if isinstance(anc, list):
        rep.ancestors = [a for a in (x.strip() for x in anc if isinstance(x, str)) if a and a not in own and a != "0"]
    if rep.ancestors:
        kinds: dict = {}
        for a in rep.ancestors:
            kinds[_id_kind(a)] = kinds.get(_id_kind(a), 0) + 1
        rep.add(COMPOSITE, "Document ancestors",
                f"Photoshop recorded {len(rep.ancestors)} other document(s) whose content was pasted or placed into this "
                "file or into a version it was saved from (" + ", ".join(f"{n} {k}" for k, n in kinds.items()) + "). "
                "Templates, copied layers and, in some Photoshop versions, Save As count too; the IDs can be matched against the DocumentID of candidate source files.")
    for key in ("xmpMM:Ingredients", "xmpMM:Manifest"):
        for ing in p.get(key) or []:
            if isinstance(ing, dict):
                ref = ing.get("stMfs:reference") if isinstance(ing.get("stMfs:reference"), dict) else ing
                rep.ingredients.append({k.split(":")[-1]: v for k, v in ref.items() if isinstance(v, str)})
    pantry = p.get("xmpMM:Pantry")
    for item in pantry if isinstance(pantry, list) else []:
        if isinstance(item, dict):
            info = {k.split(":")[-1]: _s(v) for k, v in item.items() if _s(v)}
            info["pantry"] = True
            rep.ingredients.append(info)
    if rep.ingredients:
        names = []
        for ing in rep.ingredients[:8]:
            bits = [ing.get("filePath") or ing.get("documentID") or ing.get("DocumentID") or "unnamed"]
            cam = " ".join(x for x in (ing.get("Make"), ing.get("Model")) if x)
            if cam:
                bits.append(f"from a {cam}")
            if ing.get("CreatorTool"):
                bits.append(f"made with {ing['CreatorTool']}")
            names.append(" ".join(bits))
        rep.add(COMPOSITE, "Placed documents",
                f"{len(rep.ingredients)} placed or linked document(s): " + "; ".join(names) + ".")

    # 3. pixel edits -----------------------------------------------------------------
    ps_hist = _s(p.get("photoshop:History"))
    if ps_hist:
        rep.ps_history = [ln.strip() for ln in re.split(r"[\r\n]+", ps_hist) if ln.strip()]
        low = ps_hist.lower()
        used = [t for t in CONTENT_TOOLS if re.search(r"\b" + re.escape(t) + r"\b", low)]
        rep.add(EDITED if used else INFO, "Photoshop history log",
                f"{len(rep.ps_history)} logged line(s)" + (": tools that move or replace pixels: " + ", ".join(used) if used else "") + ".")
    content = [e for e in rep.events if e.scope == "content" and e.action not in ("created",)]
    meta_only = [e for e in rep.events if e.scope == "metadata"]
    conv = [e for e in rep.events if e.action in ("converted", "derived") and e.parameters]
    psd = [e for e in conv if any(m in e.parameters for m in PSD_MIME)]
    raw = [e for e in conv if RAW_MIME.search(e.parameters)]
    agents = list(dict.fromkeys(e.agent for e in rep.events if e.agent))
    if psd:
        rep.add(EDITED, "Exported from a Photoshop document",
                f"{psd[0].parameters} ({psd[0].agent or 'unknown software'}): the image was assembled in a layered document.")
    if content:
        rep.add(EDITED, "Image saved by an editor",
                f"{len(content)} save(s) that changed the image" + (f" with {', '.join(agents)}" if agents else "")
                + f", last at {content[-1].when or 'an unrecorded time'}.")
    elif meta_only and not psd:
        rep.add(METADATA, "Metadata edits only",
                f"{len(meta_only)} recorded save(s), all marked as changing only metadata"
                + (f" ({', '.join(agents)})" if agents else "") + ": the history does not record pixel changes.")
    elif rep.events and not psd:
        rep.add(INFO, "Edit history", f"{len(rep.events)} event(s) without the changed parts recorded"
                + (f" ({', '.join(agents)})" if agents else "") + ".")
    if raw:
        rep.add(INFO, "Developed from raw", f"{raw[0].parameters} ({raw[0].agent or 'unknown software'}).")
    if tool and not rep.events:
        if any(w in tool.lower() for w in EDITOR_WORDS):
            rep.add(EDITED, "Creator tool", f"xmp:CreatorTool is {tool!r}: saved by an editor.")
        elif any(w in tool.lower() for w in VIEWER_WORDS):
            rep.add(METADATA, "Creator tool", f"xmp:CreatorTool is {tool!r}: a viewer or organiser rewrote the file "
                    "(rotation, rating or tags); it may have re-encoded the image.")
    derived = p.get("xmpMM:DerivedFrom")
    if isinstance(derived, dict):
        did = _s(derived.get("stRef:documentID"))
        if did and did != doc:
            rep.add(INFO, "Derived from another document",
                    f"Saved as or exported from document {did}"
                    + (f" (original {_s(derived.get('stRef:originalDocumentID'))})" if derived.get("stRef:originalDocumentID") else "") + ".")
    elif doc and orig and doc != orig:
        rep.add(INFO, "Derived from another document", f"DocumentID differs from OriginalDocumentID {orig}: saved as a new document.")

    # Camera Raw and Lightroom
    crs = {k[4:]: v for k, v in p.items() if k.startswith("crs:")}
    if crs:
        spots = _retouch_info(crs.get("RetouchInfo")) + _areas(crs.get("RetouchAreas"), "heal")
        local = []
        for key, kind in (("PaintBasedCorrections", "brush"), ("GradientBasedCorrections", "gradient"),
                          ("CircularGradientBasedCorrections", "radial"), ("MaskGroupBasedCorrections", "mask")):
            local += _areas(crs.get(key), kind)
        rep.spots = spots + local
        if str(crs.get("HasCrop", "")).lower() == "true":
            try:
                rep.crop = tuple(float(crs.get(k, d)) for k, d in
                                 (("CropLeft", 0), ("CropTop", 0), ("CropRight", 1), ("CropBottom", 1), ("CropAngle", 0)))
            except (TypeError, ValueError):
                rep.crop = None
        if spots:
            kinds = sorted({s.kind for s in spots})
            rep.add(EDITED, "Retouched areas",
                    f"Camera Raw or Lightroom recorded {len(spots)} spot removal area(s) ({', '.join(kinds)}): content there "
                    "was replaced from elsewhere in the image. Their positions are drawn in the tool.")
        if local:
            rep.add(EDITED, "Local corrections", f"{len(local)} local brush, gradient or mask correction(s).")
        if rep.crop is not None:
            l, t, r, b, ang = rep.crop
            rep.add(EDITED, "Cropped", f"Cropped to {100 * (r - l):.0f}% x {100 * (b - t):.0f}% of the frame"
                    + (f", rotated {ang:+.1f} degrees" if abs(ang) > 0.01 else "") + ".")
        if not (spots or local or rep.crop):
            rep.add(INFO, "Camera Raw settings", "Development settings are recorded (global adjustments only).")
    if p.get("GIMP:API") or any("gimp" in a.lower() for a in agents):
        if not content:
            rep.add(EDITED, "GIMP", "GIMP wrote this XMP packet: exported from GIMP.")

    # 4. consistency with EXIF ---------------------------------------------------------
    for key, field_ in (("tiff:Make", "make"), ("tiff:Model", "model")):
        a, b = _s(p.get(key)), exif.get(field_)
        if a and b:
            na, nb = " ".join(a.lower().split()), " ".join(b.lower().split())
            if na not in nb and nb not in na:
                rep.add(INCONSISTENT, "Camera differs", f"XMP {key} is {a!r} but EXIF says {b!r}: the metadata was copied "
                        "from another file or edited.")
    xd, ed = _date(_s(p.get("exif:DateTimeOriginal"))), _date(exif.get("datetime_original"))
    if xd and ed and abs((xd - ed).total_seconds()) > 1:
        rep.add(INCONSISTENT, "Capture time differs",
                f"XMP exif:DateTimeOriginal {xd} but EXIF {ed}: one was changed.")
    if ed:
        times = [_date(e.when) for e in rep.events]
        early = [t for t in times if t and t < ed - timedelta(hours=14)]
        if early:
            rep.add(INCONSISTENT, "Edited before capture",
                    f"A history event at {min(early)} is earlier than the capture time {ed}: a clock or date was changed.")
        md = _date(_s(p.get("xmp:ModifyDate")))
        if md and md - ed > timedelta(hours=14):
            rep.add(INFO, "Modified later", f"xmp:ModifyDate is {(md - ed).days} day(s) after capture.")

    # 5. other packets -------------------------------------------------------------------
    for other in rep.packets[1:]:
        od = other.document_id
        tool2 = _s(other.props.get("xmp:CreatorTool"))
        if other.error:
            rep.add(INFO, "Damaged packet", f"{other.source} at byte {other.offset}: {other.error}.")
        elif od and doc and od != doc:
            rep.add(INFO, "Packet of another document",
                    f"{other.source} at byte {other.offset} belongs to document {od}"
                    + (f" ({tool2})" if tool2 else "") + ": an embedded image or metadata carried over from another file.")
        else:
            rep.add(INFO, "Additional packet", f"{other.source} at byte {other.offset}" + (f" ({tool2})" if tool2 else "") + ".")
    if rep.main.error:
        rep.add(INFO, "Damaged packet", f"{rep.main.source}: {rep.main.error}.")
    return rep


def check_file(path: str, exif: dict | None = None) -> XMPReport:
    with open(path, "rb") as f:
        data = f.read()
    if exif is None:
        from gui.sherloq_app.core.history import file_facts

        exif = file_facts(path)
    return analyse(data, exif)


def summary_lines(rep: XMPReport) -> list[str]:
    if not rep.packets:
        return ["No XMP metadata in the file (never written, or removed: absence proves nothing)."]
    out = []
    if rep.creator_tool:
        out.append(f"Creator tool: {rep.creator_tool}")
    for k, v in rep.dates.items():
        out.append(f"{k}: {v}")
    for f in rep.findings:
        out.append(f"[{f.severity}] {f.title}: {f.detail}")
    return out
