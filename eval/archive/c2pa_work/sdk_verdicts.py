import sys, json, io, c2pa
sys.path.insert(0, sys.argv[1])
from gui.sherloq_app.core import c2pa as C
D = sys.argv[1] + "/tests/data/c2pa/"
MIME = {"png": "image/png", "webp": "image/webp", "tif": "image/tiff"}
def pixel(d, ext):
    j, spans, _ = C.find_jumbf(d)
    s, n = spans[0]
    pos = 40  # inside the image data, before the manifest
    if ext == "png": pos = d.find(b"IDAT") + 20
    t = bytearray(d); t[pos] ^= 0x10; return bytes(t)
def claim(d, ext):
    i = d.find(b"Sherloq test generator"); t = bytearray(d); t[i] = ord("X"); return bytes(t)
for ext in MIME:
    d = open(D + "signed." + ext, "rb").read()
    for name, data in (("signed", d), ("pixels", pixel(d, ext)), ("claim", claim(d, ext))):
        try:
            r = json.loads(c2pa.Reader(MIME[ext], io.BytesIO(data)).json())
            codes = sorted(s.get("code") for s in r.get("validation_status", []))
        except Exception as e:
            codes = ["SDK error " + type(e).__name__]
        cr = C.from_bytes(data)
        print(ext, name, "| SDK:", codes, "| ours: container", cr.container, "hash", cr.hash_ok, "signature", cr.signature_ok)
