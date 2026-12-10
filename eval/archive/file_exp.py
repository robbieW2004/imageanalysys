import sys, io, zipfile, struct, zlib; S=sys.argv[1]
import numpy as np, cv2 as cv, skimage.data as sd
from PIL import Image
from gui.sherloq_app.core import stego_file as F
img = cv.cvtColor(sd.astronaut(), cv.COLOR_RGB2BGR)
jpg = cv.imencode(".jpg", img)[1].tobytes()
png = cv.imencode(".png", img)[1].tobytes()
buf = io.BytesIO(); z = zipfile.ZipFile(buf, "w"); z.writestr("secret.txt", b"attack at dawn " * 50); z.close(); zipped = buf.getvalue()
def show(name, data):
    r = F.analyse_bytes(data)
    print(f"== {name}: {r.summary()}")
    for f in r.findings: print("   ", F.LEVEL[f.level], "|", f.title, "|", f.detail[:90], "|", f.offset, f.length)
show("clean jpeg", jpg)
show("jpeg + zip", jpg + zipped)
show("jpeg + text", jpg + b"The password is hunter2, meet at the dock.")
show("jpeg + random", jpg + np.random.default_rng(0).bytes(5000))
com = b"\xff\xfe" + struct.pack(">H", 2 + 30) + b"Created with a hiding tool v1.0"[:30]
show("jpeg COM", jpg[:2] + com + jpg[2:])
app = b"\xff\xe9" + struct.pack(">H", 2 + len(zipped)) + zipped
show("jpeg APP9 zip", jpg[:2] + app + jpg[2:])
show("jpeg garbage between", jpg[:20] + b"HIDDEN!!" + jpg[20:])
# PIL jpeg with exif thumbnail and pil writes JFIF
pim = Image.fromarray(sd.astronaut()); b = io.BytesIO(); ex = Image.Exif(); ex[0x010F] = "Cam"; pim.save(b, "JPEG", exif=ex); show("pil jpeg exif", b.getvalue())
show("clean png", png)
def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
iend = png.rfind(b"IEND") - 4
show("png + tEXt", png[:33] + chunk(b"tEXt", b"Comment\0hello world") + png[33:])
import base64
show("png + base64 text", png[:33] + chunk(b"tEXt", b"data\0" + base64.b64encode(np.random.default_rng(1).bytes(600))) + png[33:])
show("png + private chunk", png[:33] + chunk(b"stEg", zipped) + png[33:])
bad = bytearray(png); bad[40] ^= 1; show("png bad crc (byte in first IDAT?)", bytes(bad))
show("png after IEND", png + b"flag{hidden_after_iend}")
# extra rows: encode a taller image, then lower the IHDR height
tall = cv.imencode(".png", np.vstack([img, img[:64]]))[1].tobytes()
t = bytearray(tall); t[20:24] = struct.pack(">I", 512); t[29:33] = struct.pack(">I", zlib.crc32(bytes(t[12:29])) & 0xFFFFFFFF)
r = F.analyse_bytes(bytes(t)); show("png extra rows", bytes(t)); print("   full height", F.png_full_height(bytes(t), r.extra_rows).size)
# unused data after zlib stream inside IDAT
pi = Image.fromarray(sd.astronaut()[:64, :64]); b = io.BytesIO(); pi.save(b, "PNG"); p = b.getvalue()
i = p.find(b"IDAT") - 4; L = struct.unpack(">I", p[i:i+4])[0]; d = p[i+8:i+8+L] + b"SECRETDATA"
show("png zlib tail", p[:i] + chunk(b"IDAT", d) + p[i+12+L:])
g = io.BytesIO(); Image.fromarray(sd.astronaut()[:64, :64]).convert("P").save(g, "GIF", comment=b"just a comment"); gif = g.getvalue()
show("gif comment", gif); show("gif + zip", gif + zipped)
bm = io.BytesIO(); Image.fromarray(sd.astronaut()[:31, :31]).save(bm, "BMP"); bmp = bytearray(bm.getvalue())
show("bmp clean (odd width)", bytes(bmp))
off = struct.unpack("<I", bmp[10:14])[0]; stride = (31 * 3 + 3) // 4 * 4; bmp[off + stride - 1] = 0x41; show("bmp padding", bytes(bmp))
w = io.BytesIO(); Image.fromarray(sd.astronaut()[:64, :64]).save(w, "WEBP"); show("webp + text", w.getvalue() + b"hidden text after the riff chunk")
