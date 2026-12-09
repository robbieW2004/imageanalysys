import struct
import zlib

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import xmp_history as X

HEAD = (
    '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
    'xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#" '
    'xmlns:stRef="http://ns.adobe.com/xap/1.0/sType/ResourceRef#" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
    'xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" xmlns:tiff="http://ns.adobe.com/tiff/1.0/" '
    'xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:xmpNote="http://ns.adobe.com/xmp/note/" '
    'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" {attrs}>{body}'
    "</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
)


def packet(attrs="", body=""):
    return HEAD.format(attrs=attrs, body=body)


def jpeg_with(*app1: bytes) -> bytes:
    img = np.full((32, 48, 3), 128, np.uint8)
    data = cv.imencode(".jpg", img)[1].tobytes()
    segs = b"".join(b"\xff\xe1" + struct.pack(">H", len(p) + 2) + p for p in app1)
    return data[:2] + segs + data[2:]


def std(text: str) -> bytes:
    return X.JPEG_STD + text.encode()


def history(*events):
    lis = "".join(
        f'<rdf:li stEvt:action="{a}" stEvt:when="{w}" stEvt:softwareAgent="{s}"'
        + (f' stEvt:changed="{c}"' if c else "")
        + (f' stEvt:parameters="{p}"' if p else "")
        + "/>"
        for a, w, s, c, p in events
    )
    return f"<xmpMM:History><rdf:Seq>{lis}</rdf:Seq></xmpMM:History>"


def sev(rep):
    return {f.severity for f in rep.findings}


def test_no_xmp():
    rep = X.analyse(jpeg_with())
    assert rep.packets == [] and rep.findings == []
    assert "absence proves nothing" in X.summary_lines(rep)[0]


def test_metadata_only_history():
    body = history(
        ("saved", "2014-09-24T09:39:39+01:00", "Adobe Photoshop Camera Raw 8.6", "/metadata", ""),
        ("saved", "2014-09-24T09:40:00+01:00", "Adobe Bridge", "/metadata", ""),
    )
    rep = X.analyse(jpeg_with(std(packet('xmp:CreatorTool="17.1.A.2.55"', body))))
    assert rep.creator_tool == "17.1.A.2.55"
    assert [e.scope for e in rep.events] == ["metadata", "metadata"]
    assert rep.severity == X.METADATA


def test_photoshop_export_and_ancestors():
    body = history(
        ("created", "2020-01-01T10:00:00", "Adobe Photoshop 21.0 (Windows)", "", ""),
        ("saved", "2020-01-01T10:30:00", "Adobe Photoshop 21.0 (Windows)", "/", ""),
        ("converted", "2020-01-01T10:31:00", "", "", "from application/vnd.adobe.photoshop to image/jpeg"),
    ) + (
        "<photoshop:DocumentAncestors><rdf:Bag><rdf:li>xmp.did:0a1b2c</rdf:li>"
        "<rdf:li>49E7A4C1127E354470124A1976367875</rdf:li><rdf:li>xmp.did:self</rdf:li></rdf:Bag></photoshop:DocumentAncestors>"
    )
    rep = X.analyse(jpeg_with(std(packet('xmpMM:DocumentID="xmp.did:self"', body))))
    assert rep.ancestors == ["xmp.did:0a1b2c", "49E7A4C1127E354470124A1976367875"]
    assert rep.severity == X.COMPOSITE
    titles = [f.title for f in rep.findings]
    assert "Exported from a Photoshop document" in titles and "Image saved by an editor" in titles


def test_ai_source_type_and_history_log():
    attrs = 'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"'
    body = "<photoshop:History>2024-01-01 Clone Stamp\n2024-01-01 Generative Fill\n</photoshop:History>"
    rep = X.analyse(jpeg_with(std(packet(attrs, body))))
    assert rep.source_type == "trainedAlgorithmicMedia"
    assert rep.severity == X.GENERATED
    log = next(f for f in rep.findings if f.title == "Photoshop history log")
    assert "clone stamp" in log.detail and "generative fill" in log.detail
    assert len(rep.ps_history) == 2


def test_camera_raw_spots_and_crop():
    attrs = 'crs:HasCrop="True" crs:CropLeft="0.1" crs:CropTop="0.2" crs:CropRight="0.9" crs:CropBottom="0.8" crs:CropAngle="0"'
    body = (
        "<crs:RetouchInfo><rdf:Seq><rdf:li>centerX = 0.500000, centerY = 0.500000, radius = 0.040000, "
        "sourceState = sourceSetExplicitly, sourceX = 0.300000, sourceY = 0.400000, spotType = clone</rdf:li></rdf:Seq></crs:RetouchInfo>"
        '<crs:PaintBasedCorrections><rdf:Seq><rdf:li><rdf:Description crs:What="Correction">'
        "<crs:CorrectionMasks><rdf:Seq><rdf:li><rdf:Description crs:What=\"Mask/Paint\" crs:Radius=\"0.05\">"
        "<crs:Dabs><rdf:Seq><rdf:li>d 0.250000 0.300000</rdf:li><rdf:li>d 0.270000 0.320000</rdf:li></rdf:Seq></crs:Dabs>"
        "</rdf:Description></rdf:li></rdf:Seq></crs:CorrectionMasks></rdf:Description></rdf:li></rdf:Seq></crs:PaintBasedCorrections>"
    )
    rep = X.analyse(jpeg_with(std(packet(attrs, body))))
    kinds = [s.kind for s in rep.spots]
    assert kinds == ["clone", "brush"]
    assert rep.spots[0].source == (0.3, 0.4)
    assert rep.crop[:4] == (0.1, 0.2, 0.9, 0.8)
    # the centre of the frame is the centre of the cropped image too
    x, y, r, _ = rep.to_spots_px(800, 600)[0]
    assert (x, y) == (400, 300) and r > 3
    titles = {f.title for f in rep.findings}
    assert {"Retouched areas", "Local corrections", "Cropped"} <= titles


def test_exif_cross_check():
    attrs = 'tiff:Make="Canon" tiff:Model="Canon EOS 5D" exif:DateTimeOriginal="2020-05-01T12:00:00"'
    body = history(("saved", "2019-01-01T00:00:00", "Adobe Photoshop", "/", ""))
    exif = {"make": "NIKON CORPORATION", "model": "NIKON D750", "datetime_original": "2020:05:01 12:00:05"}
    rep = X.analyse(jpeg_with(std(packet(attrs, body))), exif)
    titles = [f.title for f in rep.findings if f.severity == X.INCONSISTENT]
    assert titles.count("Camera differs") == 2
    assert "Capture time differs" in titles and "Edited before capture" in titles
    same = X.analyse(jpeg_with(std(packet('tiff:Make="Canon"'))), {"make": "Canon"})
    assert not [f for f in same.findings if f.severity == X.INCONSISTENT]


def test_extended_xmp_is_merged():
    guid = "0123456789ABCDEF0123456789ABCDEF"
    main = packet(f'xmpNote:HasExtendedXMP="{guid}"')
    ext = packet("", "<photoshop:History>Paste\n</photoshop:History>").encode()
    half = len(ext) // 2
    parts = [
        X.JPEG_EXT + guid.encode() + struct.pack(">II", len(ext), off) + ext[off : off + n]
        for off, n in ((0, half), (half, len(ext) - half))
    ]
    rep = X.analyse(jpeg_with(std(main), parts[1], parts[0]))
    assert len(rep.packets) == 1 and rep.packets[0].source.endswith("+ extended")
    assert rep.ps_history == ["Paste"]


def test_png_compressed_itxt_and_other_prefix():
    text = packet('xmp:CreatorTool="GIMP 2.10"').encode()
    body = b"XML:com.adobe.xmp\x00\x01\x00\x00\x00" + zlib.compress(text)
    chunk = struct.pack(">I", len(body)) + b"iTXt" + body + struct.pack(">I", zlib.crc32(b"iTXt" + body))
    png = cv.imencode(".png", np.zeros((8, 8), np.uint8))[1].tobytes()
    data = png[:33] + chunk + png[33:]
    rep = X.analyse(data)
    assert rep.packets[0].source == "PNG iTXt" and rep.creator_tool == "GIMP 2.10"
    assert rep.severity == X.EDITED
    # Microsoft writes xmp:xmpmeta instead of x:xmpmeta
    ms = '<xmp:xmpmeta xmlns:xmp="adobe:ns:meta/">' + packet('xmp:CreatorTool="Microsoft Windows Photo Viewer 6.1"').split(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
    )[1].replace("</x:xmpmeta>", "</xmp:xmpmeta>")
    rep = X.analyse(jpeg_with(std(ms)))
    assert rep.main.error is None and rep.creator_tool.startswith("Microsoft")
    assert rep.severity == X.METADATA
