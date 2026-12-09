import io
import struct
import zipfile
import zlib

import cv2 as cv
import numpy as np
import pytest
from PIL import Image

from gui.sherloq_app.core import signatures as SG
from gui.sherloq_app.core import stego_extract as SE
from gui.sherloq_app.core import stego_file as SF
from gui.sherloq_app.core import stego_jpeg as SJ
from gui.sherloq_app.core import stego_lsb as SL
from gui.sherloq_app.core import stego_visual as SV
from gui.sherloq_app.core.jpeg import get_tables


def _natural(seed=0, shape=(384, 512)):
    """Smooth texture plus mild noise, like a downscaled photo."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(40, 215, (shape[0] // 16, shape[1] // 16, 3)).astype(np.float32)  # no clipping: it biases LSB estimators
    img = cv.resize(small, (shape[1], shape[0]), interpolation=cv.INTER_CUBIC)
    img += cv.GaussianBlur(rng.normal(0, 6, img.shape).astype(np.float32), (0, 0), 0.8) + rng.normal(0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _embed(img, rate, seed=1, sequential=False):
    rng = np.random.default_rng(seed)
    out = img.copy()
    flat = out.reshape(-1)
    if sequential:
        n = int(rate * flat.size)
        flat[:n] = (flat[:n] & 0xFE) | rng.integers(0, 2, n).astype(np.uint8)
    else:
        m = rng.random(flat.shape) < rate
        flat[m] = (flat[m] & 0xFE) | rng.integers(0, 2, int(m.sum())).astype(np.uint8)
    return out


# LSB steganalysis -----------------------------------------------------------------


def test_lsb_estimators_track_the_rate():
    img = _natural()
    clean = SL.analyse(img)
    assert not clean.flagged
    assert all(c.rate < 0.04 for c in clean.channels)
    for rate in (0.2, 0.6):
        r = SL.analyse(_embed(img, rate))
        for c in r.channels:
            assert abs(c.spa - rate) < 0.06 and abs(c.rs - rate) < 0.06, (rate, c.name, c.spa, c.rs)
        assert len(r.flagged) == 3
        assert ("LSB embedding found" if rate >= SL.STRONG else "Possible LSB embedding") in r.summary()


def test_lsb_sequential_extent_and_block_map():
    img = _natural(2)
    # a contrast stretch gives the uneven value pairs of a real photo, which the chi square attack needs
    stretched = np.clip((img.astype(np.float32) - 128) * 1.37 + 128, 0, 255).astype(np.uint8)
    assert all(c.sequential == 0 for c in SL.analyse(stretched).channels)
    r = SL.analyse(_embed(stretched, 0.4, sequential=True))
    assert all(abs(c.sequential - 0.4) < 0.07 for c in r.channels), [c.sequential for c in r.channels]
    local = img.copy()
    local[64:256, 128:384] = _embed(img[64:256, 128:384], 1.0)
    m = SL.analyse(local, block=64).block_map
    assert m[1:4, 2:6].mean() > 0.7
    assert np.r_[m[0], m[-1]].mean() < 0.15


def test_lsb_on_jpeg_files_is_not_flagged():
    img = _natural(3)
    r = SL.analyse(_embed(img, 0.5), lossy=True)
    assert not r.flagged and "Not applicable" in r.summary()


# Extraction --------------------------------------------------------------------------


def _write(planes, lay, data):
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="big" if lay.msb_first else "little")
    chans = [planes[c] for c in lay.channels]
    stack = np.stack(chans, -1) if lay.order == "rows" else np.stack([c.T for c in chans], -1)
    flat = stack.reshape(-1).copy()
    planes_read = SE.BITS[lay.bits]
    for k, b in enumerate(planes_read):
        sel = bits[k :: len(planes_read)].astype(np.uint8)
        flat[: len(sel)] = (flat[: len(sel)] & np.uint8(0xFF ^ (1 << b))) | (sel << b)
    stack = flat.reshape(stack.shape)
    out = dict(planes)
    for i, c in enumerate(lay.channels):
        out[c] = stack[..., i] if lay.order == "rows" else stack[..., i].T
    return out


def _zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("note.txt", b"the package is under the bridge " * 10)
    return buf.getvalue()


@pytest.mark.parametrize(
    "lay,data",
    [
        (SE.Layout("RGB", "b1", "rows", True), b"Meet me at the old harbour at midnight, come alone."),
        (SE.Layout("B", "b1+b2", "columns", False), (51).to_bytes(4, "big") + b"Meet me at the old harbour at midnight, come alone."),
        (SE.Layout("BGR", "b1", "rows", True), _zip()),
    ],
)
def test_extraction_finds_the_layout_and_payload(lay, data):
    img = _natural(4)
    planes = {c: img[:, :, i].copy() for i, c in enumerate("RGB")}
    found = SE.search(_write(planes, lay, data))
    assert found and found[0].layout == lay
    payload = SE.payload(_write(planes, lay, data), found[0])
    assert payload == (data[4:] if data[:4] == (51).to_bytes(4, "big") else data)


def test_extraction_has_no_false_hits_on_clean_images():
    for seed in range(3):
        img = _natural(10 + seed)
        assert SE.search({c: img[:, :, i] for i, c in enumerate("RGB")}) == []


# JPEG steganalysis ----------------------------------------------------------------------

C = cv.dct(np.eye(8), flags=cv.DCT_ROWS).T


def _decode(coef, shape, table):
    d = np.einsum("ux,buv,vy->bxy", C, coef * table, C) + 128
    h, w = shape
    return np.clip(np.rint(d), 0, 255).astype(np.uint8).reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def _gray_jpeg(q=75):
    img = cv.cvtColor(_natural(5, (512, 640)), cv.COLOR_BGR2GRAY)
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])[1], 0)


def test_jpeg_cover_is_clean_and_coefficients_recover():
    t = get_tables(75)[:, :, 0]
    r = SJ.analyse(_gray_jpeg(), t)
    assert r.reliable and r.error < 0.03
    assert r.jsteg_extent == 0 and abs(r.beta) < SJ.BETA_FLAG
    assert "No JSteg" in r.summary() and "No F5" in r.summary()
    assert r.og_measurable and r.og_score < SJ.OG_FLAG and "No OutGuess" in r.summary()
    assert not SJ.analyse(_natural(6), t).reliable  # never compressed: no grid


def test_jpeg_f5_and_jsteg_are_detected():
    t = get_tables(75)[:, :, 0]
    im = _gray_jpeg()
    coef, _ = SJ.coefficients(im.astype(np.float32), t)
    rng = np.random.default_rng(0)
    c = coef.reshape(len(coef), 64).copy()
    ac = c[:, 1:]
    m = (ac != 0) & (rng.random(ac.shape) < 0.25)
    ac[m] -= np.sign(ac[m])
    r = SJ.analyse(_decode(c.reshape(-1, 8, 8), im.shape, t), t)
    assert abs(r.beta - 0.25) < 0.06, r.betas
    c = coef.reshape(len(coef), 64).copy()
    half = c[: len(c) // 2, 1:]
    m = (half != 0) & (half != 1)
    half[m] = (half[m] & ~1) | rng.integers(0, 2, int(m.sum()))
    c[: len(c) // 2, 1:] = half
    r = SJ.analyse(_decode(c.reshape(-1, 8, 8), im.shape, t), t)
    assert abs(r.jsteg_extent - 0.5) < 0.08
    assert "JSteg style LSB embedding found" in r.summary()


def test_jpeg_outguess_simulation_keeps_histogram_and_is_detected():
    t = get_tables(75)[:, :, 0]
    im = _gray_jpeg()
    coef, _ = SJ.coefficients(im.astype(np.float32), t)
    st = SJ.outguess_embed(coef, 1.0, np.random.default_rng(5))
    ac0, ac1 = coef.reshape(-1, 64)[:, 1:], st.reshape(-1, 64)[:, 1:]
    changed = np.count_nonzero(ac0 != ac1)
    assert changed > 0.2 * np.count_nonzero((ac0 != 0) & (ac0 != 1))
    h0 = np.bincount(np.clip(ac0.ravel(), -50, 50) + 50, minlength=101)
    h1 = np.bincount(np.clip(ac1.ravel(), -50, 50) + 50, minlength=101)
    assert np.abs(h0 - h1).sum() < 0.02 * changed  # corrections restore the histogram
    back = np.abs(SJ._idct_blocks(coef, t, im.shape) - im)
    assert back.max() <= 1 and back.mean() < 0.05  # matches the decoder up to its integer IDCT
    r = SJ.analyse(SJ._idct_blocks(st, t, im.shape).astype(np.uint8), t)
    assert r.jsteg_extent == 0  # the chi square attack misses it
    assert r.og_score >= SJ.OG_STRONG and "OutGuess style embedding found" in r.summary()
    assert abs(r.og_share - 1) < 0.15
    half = SJ.outguess_embed(coef, 0.5, np.random.default_rng(6))
    r2 = SJ.analyse(SJ._idct_blocks(half, t, im.shape).astype(np.uint8), t)
    assert 0.3 < r2.og_score < 0.6


def test_jpeg_file_luma_is_the_decoder_plane(tmp_path):
    t = get_tables(75)[:, :, 0]
    img = _natural(5, (256, 320))
    path = str(tmp_path / "c.jpg")
    cv.imwrite(path, img, [cv.IMWRITE_JPEG_QUALITY, 75])
    y = SJ.file_luma(path)
    assert y.shape == (256, 320)
    from_y = SJ.analyse(cv.imread(path), t, y=y)
    from_rgb = SJ.analyse(cv.imread(path), t)
    assert from_y.error < from_rgb.error and from_y.error < 0.03
    png = str(tmp_path / "c.png")
    cv.imwrite(png, img)
    assert SJ.file_luma(png) is None


# File container ----------------------------------------------------------------------------


def _chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


def test_container_findings():
    img = _natural(7, (64, 96))
    jpg = cv.imencode(".jpg", img)[1].tobytes()
    png = cv.imencode(".png", img)[1].tobytes()
    assert SF.analyse_bytes(jpg).worst == SF.INFO
    assert SF.analyse_bytes(png).worst == SF.INFO

    r = SF.analyse_bytes(jpg + _zip())
    titles = " ".join(f.title for f in r.findings)
    assert "ZIP archive" in titles and "also a ZIP archive" in titles
    f = next(f for f in r.findings if f.ext == "zip" and f.length)
    assert (jpg + _zip())[f.offset : f.offset + f.length] == _zip()

    r = SF.analyse_bytes(png + b"flag{after_the_end}")
    assert r.worst == SF.ALERT and "flag{after_the_end}" in r.findings[0].detail

    r = SF.analyse_bytes(png[:33] + _chunk(b"stEg", _zip()) + png[33:])
    assert any("Private chunk stEg" in f.title and f.level == SF.ALERT for f in r.findings)

    bad = bytearray(png)
    bad[-20] ^= 0xFF  # inside the last IDAT: the checksum no longer matches
    assert any("checksum" in f.title for f in SF.analyse_bytes(bytes(bad)).findings)


def test_png_hidden_rows_are_found_and_rendered():
    img = _natural(8, (96, 64))
    tall = bytearray(cv.imencode(".png", img)[1].tobytes())
    tall[20:24] = struct.pack(">I", 64)  # declare 64 of the 96 rows
    tall[29:33] = struct.pack(">I", zlib.crc32(bytes(tall[12:29])) & 0xFFFFFFFF)
    r = SF.analyse_bytes(bytes(tall))
    assert r.extra_rows == 32
    full = SF.png_full_height(bytes(tall), r.extra_rows)
    assert full.size == (64, 96)
    assert np.array_equal(np.asarray(full.convert("RGB"))[:, :, ::-1], img)


def test_signatures():
    zipped = _zip()
    assert SG.identify(zipped).ext == "zip"
    assert SG.file_end(b"xx" + zipped + b"tail", 2, SG.identify(zipped)) == 2 + len(zipped)
    assert SG.looks_like_text(b"Meet me at the harbour")
    assert not SG.looks_like_text(b"UUUUUUUUUUUUUUUU")


# Visual -------------------------------------------------------------------------------------------


def test_visual_checks(tmp_path):
    bg = np.full((200, 320, 3), 180, np.uint8)
    cv.putText(bg, "HIDDEN", (20, 120), cv.FONT_HERSHEY_SIMPLEX, 2, (181, 181, 181), 6)
    r = SV.analyse(SV.Source(bg))
    assert r.faint_boxes
    assert len(np.unique(SV.random_colors(SV.Source(bg)).reshape(-1, 3), axis=0)) == 2
    assert not SV.analyse(SV.Source(_natural(9))).findings

    rgba = np.dstack([cv.cvtColor(_natural(9), cv.COLOR_BGR2RGB), np.full((384, 512), 255, np.uint8)])
    rgba[200:, :, 3] = 0
    p = tmp_path / "a.png"
    Image.fromarray(rgba, "RGBA").save(p)
    src = SV.load(str(p), None)
    assert SV.analyse(src).alpha_hidden == 184 * 512
    assert SV.under_alpha(src).shape == (384, 512, 3)

    pal = Image.fromarray(cv.cvtColor(_natural(9), cv.COLOR_BGR2RGB)).quantize(32)
    idx = np.asarray(pal).copy()
    v = int(idx[75, 100])
    region = idx[50:100, 50:150]
    region[region == v] = 32  # a second index with the same colour spells out a shape
    p2 = tmp_path / "p.png"
    q = Image.fromarray(idx, "P")
    palette = pal.getpalette()[:96]
    q.putpalette(palette + palette[3 * v : 3 * v + 3])
    q.save(p2)
    assert SV.analyse(SV.load(str(p2), None)).duplicate_entries
