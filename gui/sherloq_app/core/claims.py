"""Claims versus evidence: what the file says about itself against what it shows.

A photo file makes claims through its metadata: which camera took it, when,
where, and implicitly that it is the camera's original output. Each claim is
lined up with the independent checks that can confirm or contradict it:

* encoder signature (``core.encoder``): camera firmware or re-saving software
* processing history (``core.history``): earlier compression, crop, resize
* embedded preview (``core.metadata``): does it still show the main image
* stored pixel dimensions versus the actual size
* modification time versus capture time
* GPS clock versus camera clock
* scene light from the exposure settings versus the sun at that time and
  place (``core.daylight``)
* the editing record in the XMP metadata (``core.xmp_history``): saves that
  wrote the image, pasted documents, retouched areas, AI source type
* generation settings stored by AI image tools (``core.gen_metadata``)

Every row says which check produced it and how strong it is. Checks that need
the analyst (shadows against the sun, sensor fingerprint against the claimed
camera) are listed as not run, with the tool that runs them.

No Qt dependency.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

CONSISTENT, INCONSISTENT, UNVERIFIED, INFO = "consistent", "inconsistent", "not checked", "info"

EDITORS = (
    "photoshop", "lightroom", "gimp", "snapseed", "pixelmator", "paint.net", "affinity",
    "picasa", "acdsee", "luminar", "photoscape", "fotor", "canva", "picsart", "facetune",
    "photos", "preview", "imagemagick", "darktable", "rawtherapee", "capture one",
)  # fmt: skip


@dataclass
class Row:
    claim: str
    check: str
    status: str
    detail: str


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    def add(self, *args):
        self.rows.append(Row(*args))

    @property
    def inconsistencies(self) -> list[Row]:
        return [r for r in self.rows if r.status == INCONSISTENT]


def _parse_time(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return datetime.strptime(text.strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def _exif_dims(path: str) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            sub = im.getexif().get_ifd(0x8769)
            if 0xA002 in sub and 0xA003 in sub:
                return int(sub[0xA002]), int(sub[0xA003])
    except Exception:  # noqa: BLE001
        pass
    return None


def assess(image: np.ndarray, path: str) -> Report:
    from gui.sherloq_app.core import encoder, history, metadata, sun

    rep = Report()
    facts = history.file_facts(path)
    rep.facts = facts
    capture = sun.read_capture(path)
    with open(path, "rb") as f:
        data = f.read()
    is_jpeg = data.startswith(b"\xff\xd8")
    camera = " ".join(v for v in (facts.get("make"), facts.get("model")) if v)

    # 1. the file is the camera's original output --------------------------------
    claim = f"Original output of {camera}" if camera else "Original, unedited file"
    if camera:
        rep.add(claim, "EXIF camera", INFO, f"The metadata names {camera}. Metadata is easy to edit; the rows below test it.")
    else:
        rep.add(claim, "EXIF camera", INFO, "No camera make or model in the metadata (stripped, or not from a camera).")

    if is_jpeg:
        try:
            sig, _ = encoder.read(path)
        except ValueError as e:
            rep.add(claim, "Encoder signature", UNVERIFIED, f"Unreadable JPEG structure: {e}")
            sig = None
        if sig is not None:
            descr = encoder.describe(sig)
            standard = any("libjpeg's standard tables" in o.text for o in descr)
            jfif_first = bool(sig.app_order) and sig.app_order[0] == "APP0:JFIF"
            if standard and jfif_first:
                rep.add(claim, "Encoder signature", INCONSISTENT,
                        "libjpeg standard quantization tables and a JFIF header first: the file was last written by "
                        "general purpose software, not by camera firmware.")
            elif standard or jfif_first:
                rep.add(claim, "Encoder signature", UNVERIFIED,
                        ("libjpeg standard tables" if standard else "JFIF header first")
                        + ": common for software re-saves, but also used by some devices. Compare with a reference "
                        "file from the claimed camera in Encoder Signature.")
            else:
                rep.add(claim, "Encoder signature", CONSISTENT,
                        "Custom quantization tables and no JFIF header first, as camera firmware writes. Confirm the "
                        "tables against a reference file from the claimed camera in Encoder Signature.")
            if sig.trailer_bytes > 0:
                rep.add(claim, "File structure", INFO,
                        f"{sig.trailer_bytes} bytes follow the end of the image: phones store extra images this way; "
                        "otherwise something was appended.")
    else:
        rep.add(claim, "File format", INCONSISTENT if camera else INFO,
                f"{facts.get('format') or 'Unknown'} file: cameras write JPEG, HEIF or raw; this was converted.")

    software = facts.get("software")
    if software:
        hit = next((e for e in EDITORS if e in software.lower()), None)
        if hit:
            rep.add(claim, "EXIF software", INCONSISTENT, f"Software tag says {software!r}: processed by an editor.")
        else:
            rep.add(claim, "EXIF software", INFO, f"Software tag says {software!r} (camera firmware or phone OS versions are normal).")

    hist = history.reconstruct(image, path)
    pixel_steps = [s for s in hist.steps if s.strength in ("strong", "moderate")]
    if pixel_steps:
        rep.add(claim, "Processing history", INCONSISTENT,
                "; ".join(f"{s.title.lower()} ({s.strength})" for s in pixel_steps) + ".")
    else:
        rep.add(claim, "Processing history", CONSISTENT,
                "No earlier compression, crop or upscaling found (downscaling and crops by multiples of 8 cannot be seen).")

    if is_jpeg:
        th = metadata.compare_thumbnail(data, image)
        if not th.present:
            rep.add(claim, "Embedded preview", INFO,
                    "No embedded preview. Cameras usually write one; removing it is common when software re-saves.")
        elif th.consistent is False:
            if th.aspect_difference > 0.03:
                why = f"its aspect ratio differs by {100 * th.aspect_difference:.0f}% (cropped after capture)"
            else:
                x, y, _ = th.worst_block
                why = f"the largest difference is around x={x}, y={y} of the main image"
                if th.correlation is not None and th.correlation < 0.9:
                    why += f" (overall correlation {th.correlation:.2f})"
            rep.add(claim, "Embedded preview", INCONSISTENT, f"The preview no longer matches the image: {why}.")
        elif th.consistent:
            rep.add(claim, "Embedded preview", CONSISTENT,
                    f"The {th.thumb_size[0]}x{th.thumb_size[1]} preview matches the image (correlation {th.correlation:.2f}).")

    dims = _exif_dims(path)
    h, w = image.shape[:2]
    if dims:
        if dims in ((w, h), (h, w)):
            rep.add(claim, "Stored dimensions", CONSISTENT, f"EXIF says {dims[0]}x{dims[1]}, as the image is.")
        else:
            rep.add(claim, "Stored dimensions", INCONSISTENT,
                    f"EXIF says {dims[0]}x{dims[1]} but the image is {w}x{h}: resized or cropped after the metadata was written.")

    # 2. capture time -----------------------------------------------------------------
    original = _parse_time(facts.get("datetime_original"))
    modified = _parse_time(facts.get("datetime"))
    tclaim = f"Taken at {original:%Y-%m-%d %H:%M:%S}" if original else "Capture time"
    if original and modified:
        gap = (modified - original).total_seconds()
        if gap > 60:
            rep.add(claim, "Modification time", INCONSISTENT,
                    f"Modified {timedelta(seconds=int(gap))} after capture (EXIF DateTime later than DateTimeOriginal).")
        elif gap < -60:
            rep.add(tclaim, "Modification time", INCONSISTENT,
                    "Modification time earlier than capture time: a clock or a date was changed.")
    if original and capture.gps_time:
        local = original
        offset = capture.utc_offset
        gps_local = capture.gps_time.replace(tzinfo=None)
        diff = (local - gps_local).total_seconds()
        if offset is not None:
            err = abs(diff - offset.total_seconds())
            status = CONSISTENT if err <= 120 else INCONSISTENT
            rep.add(tclaim, "GPS clock", status,
                    f"Camera clock and GPS clock (UTC) differ by {err / 60:.0f} min after the stored time zone.")
        else:
            near = abs(diff / 900 - round(diff / 900)) * 900  # time zones are multiples of 15 min
            status = CONSISTENT if near <= 120 and abs(diff) <= 14 * 3600 else INCONSISTENT
            rep.add(tclaim, "GPS clock", status,
                    f"Camera clock minus GPS clock (UTC) is {diff / 3600:+.2f} h; a time zone explains it "
                    + ("well." if status == CONSISTENT else "poorly: one of the clocks or the date was changed."))
    from gui.sherloq_app.core import daylight

    day = daylight.check(path, capture) if original else None
    if day is not None and day.times:
        rep.add(tclaim, "Exposure against the sun", day.status, day.detail)
    elif day is not None:
        rep.add(tclaim, "Exposure", INFO, day.detail)
    if original and capture.has_place:
        rep.add(tclaim, "Sun position", UNVERIFIED,
                "Time and place are known: mark cast shadows in Shadows & Perspective to test them against the sun.")
    elif not original:
        rep.add(tclaim, "Metadata", INFO, "No capture time stored.")

    # 3. content credentials (JPEG, PNG, WebP, TIFF) ----------------------------------------
    from gui.sherloq_app.core import c2pa

    try:
        cred = c2pa.from_bytes(data)
    except Exception as e:  # damaged store: say so rather than fail the report
        cred = None
        rep.add("Content Credentials", "C2PA manifest", UNVERIFIED, f"A manifest store could not be parsed: {e}")
    if cred is not None and cred.present and cred.active is not None:
        m = cred.active
        st = cred.source_type
        cclaim = "Content Credentials" + (f": {c2pa.AI_SOURCE_TYPES.get(st, st)}" if st else "")
        who = m.signer or "an unnamed signer"
        rep.add(cclaim, "C2PA manifest", INFO,
                f"Signed by {who} with {m.generator or 'unknown software'}; "
                f"{len(m.actions)} recorded action(s): " + (", ".join(a.action for a in m.actions) or "none") + ".")
        if st in ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia"):
            rep.add(cclaim, "Declared source", INCONSISTENT if camera else INFO,
                    "The credentials declare generated content"
                    + (f", while the EXIF names a camera ({camera})." if camera else "."))
        if cred.hash_ok is True:
            rep.add(cclaim, "Data hash", CONSISTENT, "The file bytes still match the signed hash.")
        elif cred.hash_ok is False:
            rep.add(cclaim, "Data hash", INCONSISTENT, cred.hash_detail[0].upper() + cred.hash_detail[1:] + ".")
        if cred.signature_ok is True:
            rep.add(cclaim, "Signature", CONSISTENT,
                    "Valid for the embedded certificate. Whether the signer is trusted is not checked.")
        elif cred.signature_ok is False:
            rep.add(cclaim, "Signature", INCONSISTENT, cred.signature_detail[0].upper() + cred.signature_detail[1:] + ".")
        else:
            rep.add(cclaim, "Signature", UNVERIFIED, cred.signature_detail[0].upper() + cred.signature_detail[1:] + ".")

    # 4. XMP edit history ------------------------------------------------------------------
    from gui.sherloq_app.core import xmp_history

    xmp = xmp_history.analyse(data, facts)
    strong = [f for f in xmp.findings if f.severity in (xmp_history.COMPOSITE, xmp_history.EDITED, xmp_history.INCONSISTENT)]
    generated = [f for f in xmp.findings if f.severity == xmp_history.GENERATED]
    for f in generated:
        rep.add("Content source", "XMP " + f.title.lower(), INCONSISTENT if camera else INFO,
                f.detail + (f" The EXIF names a camera ({camera})." if camera else ""))
    for f in strong[:4]:
        rep.add(claim, "XMP: " + f.title.lower(), INCONSISTENT, f.detail)
    if not strong and xmp.severity == xmp_history.METADATA:
        f = next(f for f in xmp.findings if f.severity == xmp_history.METADATA)
        rep.add(claim, "XMP edit history", INFO, f.detail)

    from gui.sherloq_app.core import gen_metadata

    gen = gen_metadata.analyse(data, image, facts)
    if gen.tool is not None:
        rep.add("Content source", "Generator metadata", INCONSISTENT if camera else INFO,
                f"Generation settings of {gen.tool}" + (f" (seed {gen.fields['Seed']})" if "Seed" in gen.fields else "")
                + (f"; the EXIF names a camera ({camera})." if camera else "."))
        for sev, title, detail in gen.findings:
            if sev in (gen_metadata.FACE, gen_metadata.EDITED):
                rep.add("Content source", "Generator recipe: " + title.lower(), INFO, detail)

    # 5. place and device ------------------------------------------------------------------
    if capture.has_place:
        rep.add(f"Taken at {capture.lat:.5f}, {capture.lon:.5f}", "GPS", INFO,
                "Position from the metadata; the sun check in Shadows & Perspective tests it together with the time.")
    if camera:
        rep.add(f"Taken with this {camera}", "Sensor fingerprint", UNVERIFIED,
                "Only the sensor noise fingerprint (PRNU Identification) ties pixels to one specific camera; it needs "
                "about 20 or more flat photos from the claimed camera.")
    return rep


STATUS_COLORS = {CONSISTENT: "#2a7", INCONSISTENT: "#d22", UNVERIFIED: "#888", INFO: "#468"}


def to_html(rep: Report, title: str = "") -> str:
    rows = []
    last = None
    for r in rep.rows:
        claim = "" if r.claim == last else html.escape(r.claim)
        last = r.claim
        color = STATUS_COLORS.get(r.status, "#888")
        rows.append(
            f"<tr><td valign='top'><b>{claim}</b></td><td valign='top'>{html.escape(r.check)}</td>"
            f"<td valign='top' style='color:{color}'><b>{r.status}</b></td><td>{html.escape(r.detail)}</td></tr>"
        )
    bad = rep.inconsistencies
    verdict = (
        f"<p><b style='color:#d22'>{len(bad)} inconsistenc{'y' if len(bad) == 1 else 'ies'}</b> between what the file "
        "claims and what it shows.</p>"
        if bad
        else "<p><b>No inconsistencies found</b> by the automatic checks. That does not prove the file is authentic.</p>"
    )
    head = f"<h3>{html.escape(title)}</h3>" if title else ""
    return (
        f"{head}{verdict}<table cellspacing='0' cellpadding='5' border='1' style='border-collapse:collapse'>"
        "<tr><th>Claim</th><th>Check</th><th>Status</th><th>Detail</th></tr>"
        + "".join(rows)
        + "</table>"
    )
