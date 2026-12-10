"""Device Identifiers: who and what made a picture, and which pictures belong
together.

Cameras write their body and lens serial numbers, internal serials, shutter
and file counters into the Exif and maker notes; editors write document and
instance IDs (XMP Media Management) that a derived file keeps; phones tie a
Live Photo or burst together with a shared identifier. ExifTool reads them
all. Across a folder they link pictures to one camera body, one lens, one
owner or one source document, and the counters give an order that the
capture times must follow: a higher shutter count with an earlier date means
the clock was changed or the date was edited.

No Qt dependency.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime

IMAGE_EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".heic", ".heif", ".dng", ".cr2", ".cr3", ".nef", ".arw",
             ".orf", ".rw2", ".raf", ".pef", ".webp", ".mov", ".mp4"}

# (category, tag name pattern) matched against the tag name without its group
RULES = [
    ("Camera body", r"(Body|Camera|Internal)?SerialNumber\d?|SerialNumber|UniqueCameraModel|CameraID"),
    ("Lens", r"Lens(Serial|Firmware)\w*|LensModel|LensID"),
    ("Accessory", r"(Accessory|Flash)SerialNumber"),
    ("Firmware and software", r"\w*FirmwareVersion|Firmware(Name)?|Software|CreatorTool|HostComputer|ProcessingSoftware"),
    ("Counters", r"(Mechanical)?ShutterCount\d?|ImageCount|ImageNumber|FileIndex\d?|FileNumber|SequenceImageNumber|TotalImages"),
    ("Person", r"OwnerName|CameraOwnerName|Artist|Creator|By-line|Copyright|CopyrightNotice|Rights|Author"),
    ("Picture and document IDs", r"ImageUniqueID|(Original)?DocumentID|InstanceID|DerivedFrom\w*ID|ContentIdentifier|MediaGroupUUID|BurstUUID|ImageUID"),
]
COMPILED = [(cat, re.compile(rf"^(?:{pat})$", re.IGNORECASE)) for cat, pat in RULES]
EMPTY = {"", "0", "n/a", "none", "unknown", "0000000", "00000000", "0000000000", "olympus digital camera", "(none)"}
LINK_CATEGORIES = {"Camera body", "Lens", "Accessory", "Person", "Picture and document IDs"}
# IDs that every edit of a document shares on purpose, or that are per file
LINK_SKIP = re.compile(r"InstanceID$|HistoryInstanceID|ImageUniqueID|Copyright|Rights", re.IGNORECASE)
COUNTERS = re.compile(r"ShutterCount\d?|MechanicalShutterCount|ImageCount|ImageNumber|FileIndex\d?|FileNumber", re.IGNORECASE)


@dataclass
class Ident:
    category: str
    tag: str  # Group:Name as ExifTool names it
    value: str


@dataclass
class Record:
    path: str
    idents: list[Ident] = field(default_factory=list)
    taken: datetime | None = None
    make_model: str = ""

    def get(self, pattern: re.Pattern) -> list[Ident]:
        return [i for i in self.idents if pattern.search(i.tag.split(":")[-1])]


@dataclass
class Link:
    tag: str
    value: str
    files: list[str]


@dataclass
class OrderProblem:
    device: str
    counter: str
    earlier: tuple[str, str, str]  # (file, counter value, time) with the lower count
    later: tuple[str, str, str]


def run_exiftool(paths: list[str], exe: str | None) -> list[dict]:
    if not exe or not paths:
        return []
    out = []
    for i in range(0, len(paths), 200):
        try:
            res = subprocess.run([exe, "-j", "-G1", "-a", "-charset", "filename=utf8", *paths[i : i + 200]],
                                 capture_output=True, timeout=600, check=False)
            out += json.loads(res.stdout.decode("utf-8", "replace") or "[]")
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    return out


def _clean(v) -> str | None:
    if isinstance(v, list):
        v = ", ".join(str(x) for x in v)
    s = str(v).strip()
    if s.lower() in EMPTY or set(s) <= {"0", " ", ":"} or s.startswith("base64:") or len(s) > 300:
        return None
    return s


def _taken(tags: dict) -> datetime | None:
    for key in ("ExifIFD:DateTimeOriginal", "XMP-exif:DateTimeOriginal", "ExifIFD:CreateDate", "IFD0:ModifyDate"):
        v = tags.get(key)
        if not v:
            continue
        try:
            return datetime.strptime(str(v)[:19], "%Y:%m:%d %H:%M:%S")  # noqa: DTZ007, Exif times have no zone
        except ValueError:
            continue
    return None


def record(tags: dict) -> Record:
    r = Record(tags.get("SourceFile", ""))
    seen = set()
    for key, value in tags.items():
        if ":" not in key or key.startswith(("ICC_Profile", "Composite", "File:", "System:")):
            continue
        name = key.split(":")[-1]
        v = _clean(value)
        if v is None:
            continue
        for cat, rx in COMPILED:
            if rx.match(name):
                if (name.lower(), v) in seen:
                    break
                seen.add((name.lower(), v))
                r.idents.append(Ident(cat, key, v))
                break
    r.taken = _taken(tags)
    make = str(tags.get("IFD0:Make", "")).strip()
    model = str(tags.get("IFD0:Model", "")).strip()
    r.make_model = " ".join(x for x in (make, model) if x)
    return r


def analyse_file(path: str, exe: str | None) -> Record:
    tags = run_exiftool([path], exe)
    return record(tags[0]) if tags else Record(path)


def folder_files(folder: str) -> list[str]:
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names if os.path.splitext(n)[1].lower() in IMAGE_EXT]


def analyse_folder(folder: str, exe: str | None) -> list[Record]:
    return [record(t) for t in run_exiftool(folder_files(folder), exe)]


def links(records: list[Record]) -> list[Link]:
    """Values shared by two or more files (serials, owners, source documents)."""
    by: dict[tuple[str, str], set[str]] = {}
    for r in records:
        for i in r.idents:
            if i.category not in LINK_CATEGORIES or LINK_SKIP.search(i.tag.split(":")[-1]):
                continue
            if i.category == "Lens" and not re.search("Serial", i.tag, re.IGNORECASE):
                continue  # many lenses share a model
            name = i.tag.split(":")[-1]
            by.setdefault((name, i.value), set()).add(r.path)
    out = [Link(t, v, sorted(f)) for (t, v), f in by.items() if len(f) > 1]
    return sorted(out, key=lambda x: (-len(x.files), x.tag))


def _device(r: Record) -> str | None:
    for i in r.idents:
        if i.category == "Camera body" and re.search("Serial", i.tag, re.IGNORECASE) and not re.search("Lens|Internal", i.tag, re.IGNORECASE):
            return f"{r.make_model} serial {i.value}".strip()
    return None


def counter_order(records: list[Record]) -> list[OrderProblem]:
    """Pairs of pictures from one camera body whose counter order and capture
    time order disagree."""
    groups: dict[str, list[Record]] = {}
    for r in records:
        d = _device(r)
        if d and r.taken:
            groups.setdefault(d, []).append(r)
    problems = []
    for dev, rs in groups.items():
        names = {i.tag.split(":")[-1] for r in rs for i in r.get(COUNTERS)}
        for name in sorted(names):
            vals = []
            for r in rs:
                for i in r.get(COUNTERS):
                    if i.tag.split(":")[-1] == name:
                        num = re.sub(r"\D", "", i.value)
                        if num:
                            vals.append((int(num), r))
                        break
            vals.sort(key=lambda x: x[0])
            for (c1, r1), (c2, r2) in itertools.pairwise(vals):
                if c1 < c2 and r1.taken > r2.taken:
                    problems.append(OrderProblem(
                        dev, name,
                        (os.path.basename(r1.path), str(c1), r1.taken.isoformat(sep=" ")),
                        (os.path.basename(r2.path), str(c2), r2.taken.isoformat(sep=" ")),
                    ))
    return problems
