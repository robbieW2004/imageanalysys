"""Hiding data in images: the writing side of the Steganography tools.

Each method here has a detector elsewhere in Sherloq, and verify() runs it
on the result, so a hidden message can be checked straight away:

* a QR code or EAN-13 barcode in one bit plane of one channel or in the
  alpha channel (Hidden Codes reads it);
* a message in the low bits, in the plain layouts LSB Extraction tries
  (channels, bits, row or column order, bit order, optional length header),
  by replacement or by LSB matching (plus or minus one);
* a message scattered over pseudo random pixels chosen by a password, which
  only the password reads back (LSB Steganalysis still estimates its size);
* an image inside the low bits of another (Bit Plane Values shows it);
* text or a QR code added at a contrast of one to a few levels (Hidden
  Content and Hidden Codes reveal it);
* text in a text field with invisible characters, whitespace or homoglyphs
  (Text Steganography reads it), written into a PNG iTXt chunk or a JPEG
  comment without touching the pixels;
* a file appended after the image data, raw or as a ZIP archive (Hidden
  Data finds it);
* PVD, BPCS, stealth pnginfo and the dwtDct watermark, with the embedders
  their analysers were validated against.

Pixel methods give a PNG: any lossy save destroys low bit messages.
"""

from __future__ import annotations

import hashlib
import io
import zipfile

import cv2 as cv
import numpy as np

# codes --------------------------------------------------------------------------


def qr_mask(text: str, module: int = 3) -> np.ndarray:
    """True where a QR code (with its quiet zone) is dark."""
    q = cv.QRCodeEncoder.create().encode(text)
    if q is None or q.size == 0:
        raise ValueError("text too long for a QR code")
    q = cv.resize(q, None, fx=module, fy=module, interpolation=cv.INTER_NEAREST)
    return q == 0


_L = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
_G = ["".join("1" if c == "0" else "0" for c in p[::-1]) for p in _L]
_R = ["".join("1" if c == "0" else "0" for c in p) for p in _L]
_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def ean13_mask(digits: str, module: int = 4, height: int = 140) -> tuple[np.ndarray, str]:
    """True where an EAN-13 barcode is dark, and the 13 digits (check digit added)."""
    d = [int(c) for c in digits if c.isdigit()][:12]
    if len(d) != 12:
        raise ValueError("EAN-13 needs 12 digits")
    d.append((10 - sum(x * (3 if i % 2 else 1) for i, x in enumerate(d)) % 10) % 10)
    bits = "101" + "".join((_L if _PARITY[d[0]][i] == "L" else _G)[x] for i, x in enumerate(d[1:7]))
    bits += "01010" + "".join(_R[x] for x in d[7:]) + "101"
    row = np.array([c == "1" for c in "0" * 11 + bits + "0" * 11])
    return np.repeat(np.repeat(row[None], height, 0), module, 1), "".join(map(str, d))


def text_mask(text: str, shape: tuple[int, int], scale: float | None = None) -> np.ndarray:
    """True where text, drawn large across the image, has ink."""
    h, w = shape
    lines = text.split("\n") or [""]
    font = cv.FONT_HERSHEY_DUPLEX
    if scale is None:
        widest = max(cv.getTextSize(line or " ", font, 1, 2)[0][0] for line in lines)
        scale = max(0.5, min(0.9 * w / max(widest, 1), 0.8 * h / (len(lines) * 40)))
    thick = max(1, int(scale * 2))
    mask = np.zeros((h, w), np.uint8)
    line_h = int(40 * scale)
    y = (h - line_h * len(lines)) // 2 + line_h
    for line in lines:
        tw = cv.getTextSize(line, font, scale, thick)[0][0]
        cv.putText(mask, line, ((w - tw) // 2, y), font, scale, 255, thick, cv.LINE_AA)
        y += line_h
    return mask > 127


def busiest_position(image: np.ndarray, size: tuple[int, int]) -> tuple[int, int]:
    """Top left corner of the most textured window of ``size`` (h, w), where
    a change shows least."""
    g = image if image.ndim == 2 else cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    h, w = size
    if h >= g.shape[0] or w >= g.shape[1]:
        return 0, 0
    var = cv.blur(g * g, (w, h)) - cv.blur(g, (w, h)) ** 2
    ys, xs = h // 2, w // 2
    var = var[ys : g.shape[0] - (h - ys), xs : g.shape[1] - (w - xs)]
    y, x = np.unravel_index(int(np.argmax(var)), var.shape)
    return int(y), int(x)


CHANNEL_INDEX = {"Blue": 0, "Green": 1, "Red": 2, "Alpha": 3}


def hide_mask_in_plane(
    image: np.ndarray, mask: np.ndarray, channel: str = "Red", bit: int = 0, y: int = 0, x: int = 0, invert: bool = False
) -> np.ndarray:
    """Write a dark/light mask into one bit plane: light = 1 (dark = 1 when
    ``invert``). ``channel`` is Blue, Green, Red, Alpha (added when missing)
    or Gray. The mask is clipped to the image."""
    out = np.asarray(image).copy()
    if channel == "Alpha":
        if out.ndim == 2:
            out = cv.cvtColor(out, cv.COLOR_GRAY2BGR)
        if out.shape[2] == 3:
            out = np.dstack([out, np.full(out.shape[:2], 255, np.uint8)])
    h = min(mask.shape[0], out.shape[0] - y)
    w = min(mask.shape[1], out.shape[1] - x)
    if h <= 0 or w <= 0:
        raise ValueError("the position is outside the image")
    m = mask[:h, :w]
    val = (m if invert else ~m).astype(np.uint8)
    plane = out[y : y + h, x : x + w] if out.ndim == 2 else out[y : y + h, x : x + w, CHANNEL_INDEX[channel]]
    plane &= np.uint8(255 ^ (1 << bit))
    plane |= val << bit
    return out


def faint_overlay(image: np.ndarray, mask: np.ndarray, amplitude: int = 2, y: int = 0, x: int = 0) -> np.ndarray:
    """Raise every channel by ``amplitude`` levels where the mask is set."""
    out = np.asarray(image).astype(np.int16)
    h = min(mask.shape[0], out.shape[0] - y)
    w = min(mask.shape[1], out.shape[1] - x)
    m = mask[:h, :w]
    region = out[y : y + h, x : x + w]
    if region.ndim == 3:
        region[..., :3][m] += amplitude
    else:
        region[m] += amplitude
    return np.clip(out, 0, 255).astype(np.uint8)


def flat_windows(image: np.ndarray, size: tuple[int, int], count: int = 12, margin: int = 0) -> list[tuple[int, int]]:
    """Top left corners of the ``count`` flattest non overlapping windows of
    ``size`` (lowest variance of the gray image), leaving out windows that
    touch clipped black or white, where a raised mark would be cut off."""
    g = image if image.ndim == 2 else cv.cvtColor(np.ascontiguousarray(image[:, :, :3]), cv.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    hh, ww = size
    if hh > g.shape[0] or ww > g.shape[1]:
        return []
    k = np.ones((hh, ww), np.uint8)
    var = cv.blur(g * g, (ww, hh)) - cv.blur(g, (ww, hh)) ** 2
    bad = (cv.dilate(g, k) > 255 - margin - 2) | (cv.erode(g, k) < 2)
    var[bad] = np.inf
    # the blur and morphology windows are centred: move to top left corners
    var = var[hh // 2 : g.shape[0] - (hh - hh // 2) + 1, ww // 2 : g.shape[1] - (ww - ww // 2) + 1]
    out = []
    for _ in range(count):
        i = int(np.argmin(var))
        if not np.isfinite(var.flat[i]):
            break
        y, x = divmod(i, var.shape[1])
        out.append((y, x))
        var[max(0, y - hh + 1) : y + hh, max(0, x - ww + 1) : x + ww] = np.inf
    return out


def faint_qr(image: np.ndarray, text: str, module: int = 3, amplitude: int = 4, tries: int = 24):
    """A QR code raised by ``amplitude`` levels (its light modules and quiet
    zone, so the code has a clean border) in a flat area. Up to ``tries``
    flat windows are tried and the first where Hidden Codes' contrast view
    decodes the code is kept. Returns (image, (y, x), decoded)."""
    from gui.sherloq_app.core import hidden_codes

    mask = qr_mask(text, module)
    spots = flat_windows(image, mask.shape, tries, amplitude)
    if not spots:
        raise ValueError("the QR code is larger than the image, or the image has no area that is not clipped")
    det = hidden_codes._Detectors()
    # the check runs on the whole contrast view, as Hidden Codes sees it: the
    # residual is local, so only the code's surroundings are recomputed per try
    pad = 20
    views = [v.copy() for _, v, _ in hidden_codes.contrast_views(image)]
    for y, x in spots:
        out = faint_overlay(image, ~mask, amplitude, y, x)
        y0, x0 = max(0, y - pad), max(0, x - pad)
        y1, x1 = y + mask.shape[0] + pad, x + mask.shape[1] + pad
        local = [v for _, v, _ in hidden_codes.contrast_views(out[y0:y1, x0:x1])]
        for full, part in zip(views, local):
            saved = full[y0:y1, x0:x1].copy()
            full[y0:y1, x0:x1] = part
            hit = any(t == text for _, t, _ in det.run(full, barcodes=False))
            full[y0:y1, x0:x1] = saved
            if hit:
                return out, (y, x), True
    y, x = spots[0]
    return faint_overlay(image, ~mask, amplitude, y, x), (y, x), False


# low bit messages -----------------------------------------------------------------


def _planes(image: np.ndarray) -> dict[str, np.ndarray]:
    """Writable views of the channels by name, as LSB Extraction names them
    (R, G, B, A in a colour image, Y in a gray one)."""
    if image.ndim == 2:
        return {"Y": image}
    names = "BGRA"[: image.shape[2]]
    return {n: image[:, :, i] for i, n in enumerate(names)}


BITS = {"b1": (0,), "b2": (1,), "b1+b2": (1, 0)}


def lsb_capacity(image: np.ndarray, channels: str, bits: str) -> int:
    return image.shape[0] * image.shape[1] * len(channels) * len(BITS[bits]) // 8


def lsb_write(
    image: np.ndarray,
    payload: bytes,
    channels: str = "RGB",
    bits: str = "b1",
    order: str = "rows",
    msb_first: bool = True,
    header: bool = False,
    matching: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Write ``payload`` in the layout stego_extract reads (samples taken
    pixel by pixel in ``channels`` order, row or column order, planes of
    ``bits`` in turn), optionally after a 4 byte big endian length.
    ``matching`` changes a sample by plus or minus one instead of setting
    its bit (single plane layouts only)."""
    out = np.asarray(image).copy()
    planes = _planes(out)
    if any(c not in planes for c in channels):
        raise ValueError(f"the image has no channel {channels}")
    data = (len(payload).to_bytes(4, "big") if header else b"") + payload
    cap = lsb_capacity(out, channels, bits)
    if len(data) > cap:
        raise ValueError(f"{len(data):,} bytes do not fit: the layout holds {cap:,}")
    stream = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="big" if msb_first else "little")
    pl = BITS[bits]
    per_pixel = len(channels) * len(pl)
    pixels = -(-len(stream) // per_pixel)
    h, w = out.shape[:2]
    stack = np.stack([planes[c] for c in channels], -1)  # h, w, k
    if order == "rows":
        flat = stack.reshape(-1, len(channels))
        idx = np.arange(pixels)
    else:
        flat = stack.transpose(1, 0, 2).reshape(-1, len(channels))
        idx = np.arange(pixels)
    samples = flat[idx].reshape(-1).astype(np.int16)  # sample order: pixel, then channel
    want = np.zeros((len(samples), len(pl)), np.uint8)
    padded = np.zeros(len(samples) * len(pl), np.uint8)
    padded[: len(stream)] = stream
    want[:] = padded.reshape(len(samples), len(pl))
    used = np.zeros(len(samples) * len(pl), bool)
    used[: len(stream)] = True
    used = used.reshape(len(samples), len(pl))
    rng = rng or np.random.default_rng()
    for j, b in enumerate(pl):
        cur = (samples >> b) & 1
        diff = used[:, j] & (cur != want[:, j])
        if matching and len(pl) == 1 and b == 0:
            step = rng.choice(np.array([-1, 1], np.int16), len(samples))
            step[samples == 0] = 1
            step[samples == 255] = -1
            samples[diff] += step[diff]
        else:
            samples[diff] ^= 1 << b
    flat[idx] = samples.reshape(-1, len(channels)).astype(np.uint8)
    if order == "rows":
        stack = flat.reshape(h, w, len(channels))
    else:
        stack = flat.reshape(w, h, len(channels)).transpose(1, 0, 2)
    for i, c in enumerate(channels):
        planes[c][...] = stack[:, :, i]
    return out


def _key_positions(n: int, password: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(password.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(seed).permutation(n)


MAGIC = b"SQ1"


def keyed_write(image: np.ndarray, payload: bytes, password: str, matching: bool = True, rng=None) -> np.ndarray:
    """Scatter "SQ1" + 4 byte length + payload over the lowest bits of all
    colour samples in an order set by the password."""
    out = np.asarray(image).copy()
    samples = out.reshape(-1) if out.ndim == 2 else out[:, :, : min(3, out.shape[2])].reshape(-1)
    if out.ndim == 3 and out.shape[2] == 4:
        samples = out[:, :, :3].copy().reshape(-1)
    data = MAGIC + len(payload).to_bytes(4, "big") + payload
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    if len(bits) > samples.size:
        raise ValueError(f"{len(payload):,} bytes do not fit: the image holds {samples.size // 8 - 7:,}")
    pos = _key_positions(samples.size, password)[: len(bits)]
    v = samples[pos].astype(np.int16)
    diff = (v & 1) != bits
    if matching:
        rng = rng or np.random.default_rng()
        step = rng.choice(np.array([-1, 1], np.int16), len(v))
        step[v == 0] = 1
        step[v == 255] = -1
        v[diff] += step[diff]
    else:
        v[diff] ^= 1
    samples[pos] = v.astype(np.uint8)
    if out.ndim == 2:
        return samples.reshape(out.shape)
    out[:, :, :3] = samples.reshape(out.shape[0], out.shape[1], 3)
    return out


def keyed_read(image: np.ndarray, password: str) -> bytes | None:
    img = np.asarray(image)
    samples = img.reshape(-1) if img.ndim == 2 else img[:, :, :3].reshape(-1)
    order = _key_positions(samples.size, password)
    head = np.packbits(samples[order[:56]] & 1).tobytes()
    if head[:3] != MAGIC:
        return None
    n = int.from_bytes(head[3:7], "big")
    if 56 + n * 8 > samples.size:
        return None
    return np.packbits(samples[order[56 : 56 + n * 8]] & 1).tobytes()


def image_in_image(cover: np.ndarray, secret: np.ndarray, bits: int = 2) -> np.ndarray:
    """The top ``bits`` of the secret (resized to the cover) in the cover's
    lowest ``bits``."""
    c = np.asarray(cover)
    s = cv.resize(np.asarray(secret), (c.shape[1], c.shape[0]), interpolation=cv.INTER_AREA)
    if s.ndim == 2 and c.ndim == 3:
        s = cv.cvtColor(s, cv.COLOR_GRAY2BGR)
    if s.ndim == 3 and c.ndim == 2:
        s = cv.cvtColor(s[:, :, :3], cv.COLOR_BGR2GRAY)
    if s.ndim == 3 and s.shape[2] != c.shape[2]:
        s = s[:, :, :3] if c.shape[2] == 3 else np.dstack([s[:, :, :3], np.full(s.shape[:2], 255, np.uint8)])
    keep = np.uint8((0xFF << bits) & 0xFF)
    out = (c & keep) | (s >> (8 - bits))
    if out.ndim == 3 and c.shape[2] == 4:
        out[:, :, 3] = c[:, :, 3]
    return out


def reveal_image(image: np.ndarray, bits: int = 2) -> np.ndarray:
    img = np.asarray(image)
    low = (img & ((1 << bits) - 1)).astype(np.uint16) << (8 - bits)
    return np.clip(low + (1 << (7 - bits)), 0, 255).astype(np.uint8)


# file level ------------------------------------------------------------------------


def png_bytes(image: np.ndarray) -> bytes:
    ok, buf = cv.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    import zlib

    return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")


def add_text_field(data: bytes, key: str, text: str) -> tuple[bytes, str]:
    """Store text without touching the pixels: a PNG iTXt chunk before IEND,
    or a JPEG comment segment after SOI. Other formats are converted to
    PNG first. Returns the bytes and their extension."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        body = key.encode("latin-1", "replace")[:79] + b"\x00\x00\x00\x00\x00" + text.encode("utf-8")
        end = data.rfind(b"IEND") - 4
        return data[:end] + _png_chunk(b"iTXt", body) + data[end:], "png"
    if data[:2] == b"\xff\xd8":
        body = text.encode("utf-8")
        if len(body) > 65533:
            raise ValueError("a JPEG comment holds at most 65,533 bytes")
        return data[:2] + b"\xff\xfe" + (len(body) + 2).to_bytes(2, "big") + body + data[2:], "jpg"
    from PIL import Image

    im = Image.open(io.BytesIO(data))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return add_text_field(buf.getvalue(), key, text)


def append_payload(data: bytes, payload: bytes, name: str = "hidden.bin", as_zip: bool = True) -> bytes:
    """The file with ``payload`` after its end, raw or as a ZIP archive
    (which unzip tools open straight from the image)."""
    if not as_zip:
        return data + payload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, payload)
    return data + buf.getvalue()


# verification ----------------------------------------------------------------------


def verify_codes(image: np.ndarray, expected: str) -> tuple[bool, str]:
    from gui.sherloq_app.core import hidden_codes

    r = hidden_codes.search(image)
    ok = any(c.text == expected for c in r.codes)
    return ok, "<br>".join(r.summary_lines())


def verify_lsb(png: bytes, expected: bytes) -> tuple[bool, str]:
    import os
    import tempfile

    from gui.sherloq_app.core import stego_extract as X

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(png)
        path = f.name
    try:
        planes = X.load_planes(path)
    finally:
        os.unlink(path)
    cands = X.search(planes)
    for c in cands:
        body = X.payload(planes, c)
        if expected[:64] in body or body[:64] in expected and len(body) >= min(len(expected), 8):
            return True, f"LSB Extraction reads it with layout {c.layout.label}: {c.kind}."
    return False, f"LSB Extraction did not recognise it ({len(cands)} candidate layouts): plain random or binary data is not recognised."


def verify_lsb_estimate(image: np.ndarray) -> str:
    from gui.sherloq_app.core import stego_lsb

    return stego_lsb.analyse(image).summary()


def verify_text(data: bytes, expected: str) -> tuple[bool, str]:
    from gui.sherloq_app.core import stego_text

    r = stego_text.analyse(data)
    ok = any(h.decoded and expected in h.decoded for h in r.hidden)
    return ok, "<br>".join(r.summary_lines())


def verify_file(data: bytes) -> tuple[bool, str]:
    from gui.sherloq_app.core import stego_file

    r = stego_file.analyse_bytes(data)
    return bool(r.findings), r.summary()


# palette positions (EzStego) -----------------------------------------------------------


def to_palette(image: np.ndarray, colors: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Index map and RGB palette: quantized (median cut, Floyd Steinberg) unless
    the image already has at most ``colors`` colours."""
    from PIL import Image

    from gui.sherloq_app.core import stego_palette as SP

    img = np.asarray(image)
    src = SP.load(None, img)
    if src is not None and len(src.palette) <= colors:
        return src.index.astype(np.int64), src.palette
    rgb = img[..., 2::-1] if img.ndim == 3 else np.dstack([img] * 3)
    p = Image.fromarray(np.ascontiguousarray(rgb)).quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    pal = np.asarray(p.getpalette(), np.uint8).reshape(-1, 3)
    idx = np.asarray(p).astype(np.int64)
    return idx, pal[: max(int(idx.max()) + 1, 2)]


def palette_png(index: np.ndarray, palette: np.ndarray) -> bytes:
    from PIL import Image

    im = Image.fromarray(index.astype(np.uint8), "P")
    im.putpalette(palette.astype(np.uint8).ravel().tolist())
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=False)
    return buf.getvalue()


def _palette_slots(index: np.ndarray, palette: np.ndarray, order_name: str, password: str):
    """Ranks of every pixel in the chosen order, the pixels that can carry a
    bit (their rank has a partner) in embedding order, and the order."""
    from gui.sherloq_app.core import stego_palette as SP

    order = SP.path_order(palette) if order_name == "colour path" else SP.luminance_order(palette)
    n = len(order)
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    r = rank[index.ravel()]
    slots = np.flatnonzero(r < n - n % 2)
    if password:
        slots = np.random.default_rng(np.frombuffer(hashlib.sha256(b"EzStego" + password.encode()).digest(), np.uint32)).permutation(slots)
    return r, slots, order


def palette_embed(index: np.ndarray, palette: np.ndarray, payload: bytes, order_name: str = "colour path", password: str = "") -> np.ndarray:
    """EzStego: every pixel's position in a sorted copy of the palette gets a
    message bit in its lowest bit (the pixel then points at the neighbouring
    colour of the sorted order). From the first pixel on, or in an order set
    by a password. A 4 byte length comes first."""
    r, slots, order = _palette_slots(index, palette, order_name, password)
    bits = np.unpackbits(np.frombuffer(len(payload).to_bytes(4, "big") + payload, np.uint8)).astype(np.int64)
    if len(bits) > len(slots):
        raise ValueError(f"the message needs {len(bits) // 8:,} bytes, the image holds {len(slots) // 8 - 4:,}")
    p = slots[: len(bits)]
    flat = index.ravel().copy()
    flat[p] = order[(r[p] & ~1) | bits]
    return flat.reshape(index.shape)


def palette_extract(index: np.ndarray, palette: np.ndarray, order_name: str = "colour path", password: str = "") -> bytes | None:
    r, slots, _ = _palette_slots(index, palette, order_name, password)
    if len(slots) < 32:
        return None
    n = int.from_bytes(np.packbits((r[slots[:32]] & 1).astype(np.uint8)).tobytes(), "big")
    if 32 + 8 * n > len(slots):
        return None
    return np.packbits((r[slots[32 : 32 + 8 * n]] & 1).astype(np.uint8)).tobytes()


def verify_palette(png: bytes, order_name: str) -> tuple[bool, str]:
    """Palette Steganalysis on the file, and whether it flags the order used."""
    import os
    import tempfile

    from gui.sherloq_app.core import stego_palette as SP

    fd, path = tempfile.mkstemp(suffix=".png")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(png)
        rep = SP.analyse(path)
    finally:
        os.remove(path)
    name = "shortest colour path" if order_name == "colour path" else "luminance"
    hit = next((o for o in rep.orders if o.name == name), None)
    return bool(hit is not None and hit.flagged), rep.summary()


# printer tracking dots ----------------------------------------------------------------


def docucolor_grid(minute: int, hour: int, day: int, month: int, year: int, serial: str) -> np.ndarray:
    """The Xerox DocuColor 8 x 15 dot grid as the EFF decoded it: row 0 and
    column 0 hold odd parity, rows 1 to 7 carry weights 64 to 1, and the
    columns (EFF numbering 1 to 15) minute 2, hour 5, day 6, month 7, year 8
    and the serial number in two digit groups in columns 13, 12, 11 (and 14
    for an eight digit serial)."""
    digits = "".join(ch for ch in serial if ch.isdigit())
    if len(digits) not in (6, 8):
        raise ValueError("the serial number needs 6 or 8 digits")
    groups = [int(digits[i : i + 2]) for i in range(0, len(digits), 2)]
    vals = {2: minute, 5: hour, 6: day, 7: month, 8: year % 100, 13: groups[-3], 12: groups[-2], 11: groups[-1]}
    if len(groups) == 4:
        vals[14] = groups[0]
    g = np.zeros((8, 15), np.uint8)
    for c, v in vals.items():
        if not 0 <= v < 128:
            raise ValueError(f"value {v} does not fit 7 bits")
        for k in range(7):
            g[1 + k, c - 1] = (v >> (6 - k)) & 1
    for r in range(1, 8):
        if g[r, 1:].sum() % 2 == 0:
            g[r, 0] = 1
    for c in range(15):
        if g[1:, c].sum() % 2 == 0:
            g[0, c] = 1
    return g


def tracking_dots(
    image: np.ndarray, grid: np.ndarray, dpi: float = 600, pitch_mm: float = 1.0, period=(20, 12), strength: int = 40,
    dot_mm: float = 0.1,
) -> np.ndarray:
    """Print the grid as faint yellow dots (blue lowered by ``strength``) on
    a lattice of ``pitch_mm``, repeated every ``period`` cells over the page,
    as a colour laser printer does. Dots fall on paper only: on ink a yellow
    dot is invisible anyway."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    img = img[:, :, :3]
    h, w = img.shape[:2]
    p = dpi / 25.4 * pitch_mm
    r = max(dpi / 25.4 * dot_mm, 0.6)
    lay = np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(grid)
    off = p * 2
    for ty in range(int(h / p / period[1]) + 2):
        for tx in range(int(w / p / period[0]) + 2):
            for gy, gx in zip(ys, xs):
                x = (tx * period[0] + gx) * p + off
                y = (ty * period[1] + gy) * p + off
                if x < w and y < h:
                    cv.circle(lay, (round(x * 4), round(y * 4)), round(r * 4), 255, -1, cv.LINE_AA, shift=2)
    out = img.astype(np.float32)
    paper = (out[:, :, 1] > 150) & (out[:, :, 2] > 150)
    out[:, :, 0] -= strength * lay.astype(np.float32) / 255 * paper
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def verify_dots(image: np.ndarray, dpi: float, expected: tuple) -> tuple[bool, str]:
    from gui.sherloq_app.core import trackdots as TD

    res = TD.analyse(image, dpi)
    d = res.docucolor
    got = None if d is None else (d.minute, d.hour, d.day, d.month, d.year, d.serial)
    return got == expected, res.summary()
