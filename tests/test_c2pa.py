"""C2PA parsing against files signed by the reference c2pa SDK (c2pa-python
0.92) with a throwaway test certificate chain. The SDK reported
assertion.dataHash.mismatch for the pixel tampered copy and
claimSignature.mismatch for the claim tampered copy made the same way here."""

import os

import pytest

from gui.sherloq_app.core import c2pa

DATA = os.path.join(os.path.dirname(__file__), "data", "c2pa")


def _bytes(name):
    with open(os.path.join(DATA, name), "rb") as f:
        return f.read()


def _tamper_pixels(data):
    sos = data.rfind(b"\xff\xda")
    t = bytearray(data)
    t[sos + 100] ^= 0x10
    return bytes(t)


def _tamper_claim(data):
    i = data.find(b"Sherloq test generator")
    t = bytearray(data)
    t[i] = ord("X")
    return bytes(t)


def test_signed_manifest_read():
    cred = c2pa.from_bytes(_bytes("signed.jpg"))
    assert cred.present and cred.active is not None
    m = cred.active
    assert m.title == "signed.jpg"
    assert m.generator.startswith("Sherloq test generator")
    assert m.signer == "CN=Test Signer, O=Sherloq Test"
    assert m.issuer == "CN=Test Root CA, O=Sherloq Test"
    assert m.alg == "ES256"
    assert [a.action for a in m.actions] == ["c2pa.created", "c2pa.color_adjustments"]
    assert m.actions[1].software == "Test Editor"
    assert cred.source_type == "digitalCapture"
    assert cred.hash_ok is True


def test_ai_source_type():
    cred = c2pa.from_bytes(_bytes("ai.jpg"))
    assert cred.source_type == "trainedAlgorithmicMedia"
    assert any("trained model" in line for line in c2pa.describe(cred))


def test_pixel_tampering_breaks_data_hash():
    cred = c2pa.from_bytes(_tamper_pixels(_bytes("signed.jpg")))
    assert cred.hash_ok is False


def test_claim_tampering_breaks_signature():
    pytest.importorskip("cryptography")
    good = c2pa.from_bytes(_bytes("signed.jpg"))
    assert good.signature_ok is True
    bad = c2pa.from_bytes(_tamper_claim(_bytes("signed.jpg")))
    assert bad.signature_ok is False
    assert bad.hash_ok is True  # the pixels are untouched


def test_plain_jpeg_has_none():
    import cv2 as cv
    import numpy as np

    ok, buf = cv.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))
    cred = c2pa.from_bytes(buf.tobytes())
    assert not cred.present
    assert c2pa.describe(cred) == ["No C2PA Content Credentials in this file."]


def test_cbor_roundtrip_and_types():
    v = ["Signature1", b"\x01\x02", b"", "x" * 300, 70000, -5]
    assert c2pa.cbor_loads(c2pa.cbor_dumps(v)) == v
    assert c2pa.cbor_loads(bytes([0xF9, 0x3C, 0x00])) == 1.0  # half float
    assert c2pa.cbor_loads(bytes([0x9F, 0x01, 0x02, 0xFF])) == [1, 2]  # indefinite array
    t = c2pa.cbor_loads(bytes([0xD2, 0x80]))
    assert isinstance(t, c2pa.Tagged) and t.tag == 18


def test_claims_report_rows(tmp_path):
    import cv2 as cv

    from gui.sherloq_app.core import claims

    p = tmp_path / "t.jpg"
    p.write_bytes(_tamper_pixels(_bytes("signed.jpg")))
    rep = claims.assess(cv.imread(str(p)), str(p))
    rows = {r.check: r for r in rep.rows if r.claim.startswith("Content Credentials")}
    assert rows["Data hash"].status == claims.INCONSISTENT
    assert "captured by a camera" in rows["Data hash"].claim


# PNG (caBX chunk), WebP (C2PA chunk) and TIFF (tag 52545), signed by the same
# SDK without thumbnails. The SDK reported assertion.dataHash.mismatch and
# claimSignature.mismatch for copies tampered as below, and nothing but the
# untrusted test certificate for the originals.
FORMATS = [("signed.png", "PNG"), ("signed.webp", "WebP"), ("signed.tif", "TIFF")]


def _flip(data, pos):
    t = bytearray(data)
    t[pos] ^= 0x10
    return bytes(t)


def _image_byte(name, data):
    # a byte of image data outside the manifest: PNG pixels follow the caBX
    # chunk, WebP and TIFF put the image before it
    return data.find(b"IDAT") + 20 if name.endswith(".png") else 40


@pytest.mark.parametrize("name,container", FORMATS)
def test_other_containers_read_and_verify(name, container):
    data = _bytes(name)
    cred = c2pa.from_bytes(data)
    assert cred.present and cred.container == container
    m = cred.active
    assert m.title == name and m.generator.startswith("Sherloq test generator")
    assert m.signer == "CN=Test Signer, O=Sherloq Test"
    assert cred.source_type == "digitalCapture"
    assert cred.hash_ok is True
    assert f"in the {container} file" in c2pa.describe(cred)[0]
    assert c2pa.from_bytes(_flip(data, _image_byte(name, data))).hash_ok is False


@pytest.mark.parametrize("name,container", FORMATS)
def test_other_containers_signature(name, container):
    pytest.importorskip("cryptography")
    data = _bytes(name)
    assert c2pa.from_bytes(data).signature_ok is True
    bad = c2pa.from_bytes(_tamper_claim(data))
    assert bad.signature_ok is False and bad.hash_ok is True


def test_plain_png_webp_tiff_have_none():
    import cv2 as cv
    import numpy as np

    img = np.zeros((16, 16, 3), np.uint8)
    for ext in (".png", ".webp", ".tif"):
        ok, buf = cv.imencode(ext, img)
        assert not c2pa.from_bytes(buf.tobytes()).present
    assert not c2pa.from_bytes(b"").present and not c2pa.from_bytes(b"RIFF\x00\x00").present
