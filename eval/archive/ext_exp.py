import sys, time, io, zipfile; S=sys.argv[1]
import numpy as np, cv2 as cv, skimage.data as sd
from gui.sherloq_app.core import stego_extract as E
fp = 0
for n in ("astronaut", "coffee", "chelsea", "rocket", "immunohistochemistry", "hubble_deep_field", "camera", "page", "text", "horse", "checkerboard", "logo", "binary_blobs", "moon", "clock", "grass", "gravel", "brick"):
    im = getattr(sd, n)()
    if im.dtype == bool: im = im.astype(np.uint8) * 255
    planes = {"Y": im} if im.ndim == 2 else {c: im[:, :, i] for i, c in enumerate("RGBA"[: im.shape[2]])}
    t = time.time(); c = E.search(planes)
    if c: fp += 1; print("FP", n, [E.describe(x) for x in c[:3]])
    print(n, len(E.layouts(planes)), "layouts", round(time.time() - t, 2), "s")
print("false positives:", fp)
im = cv.cvtColor(sd.astronaut(), cv.COLOR_RGB2BGR)[:, :, ::-1].copy()  # RGB
planes = {c: im[:, :, i].copy() for i, c in enumerate("RGB")}
def write(planes, lay, data):
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="big" if lay.msb_first else "little")
    chans = [planes[c] for c in lay.channels]
    h, w = chans[0].shape
    stack = np.stack(chans, -1) if lay.order == "rows" else np.stack([c.T for c in chans], -1)
    flat = stack.reshape(-1).copy()
    pl = E.BITS[lay.bits]
    nb = len(pl)
    for k, b in enumerate(pl):
        sel = bits[k::nb]
        flat[: len(sel)] = (flat[: len(sel)] & ~np.uint8(1 << b)) | (sel.astype(np.uint8) << b)
    stack = flat.reshape(stack.shape)
    out = dict(planes)
    for i, c in enumerate(lay.channels):
        out[c] = stack[..., i] if lay.order == "rows" else stack[..., i].T
    return out
msg = b"Meet me at the old harbour at midnight. Bring the documents and come alone."
buf = io.BytesIO(); z = zipfile.ZipFile(buf, "w"); z.writestr("secret.txt", msg * 20); z.close(); zipped = buf.getvalue()
tests = [(E.Layout("RGB", "b1", "rows", True), msg), (E.Layout("B", "b1+b2", "columns", False), len(msg).to_bytes(4, "big") + msg),
         (E.Layout("BGR", "b1", "rows", True), zipped), (E.Layout("G", "b2", "rows", True), b"\x89PNG\r\n\x1a\n" + bytes(200))]
for lay, data in tests:
    p2 = write(planes, lay, data)
    c = E.search(p2)
    best = c[0] if c else None
    ok = best is not None and best.layout == lay
    pay = E.payload(p2, best) if best else b""
    print("OK" if ok else "MISS", lay.label, "->", E.describe(best) if best else None, "| payload starts", pay[:30], len(pay))
