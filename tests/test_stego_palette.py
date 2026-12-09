import numpy as np
import pytest
from PIL import Image

from gui.sherloq_app.core import stego_extract as SE
from gui.sherloq_app.core import stego_palette as SP


def _photo(seed=0, h=240, w=320):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([120 + 80 * np.sin(x / 37 + c) * np.cos(y / 29 - c) for c in (0, 1, 2)], -1)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _quantized(seed=0, colors=128):
    p = Image.fromarray(_photo(seed)).quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    idx = np.asarray(p).astype(np.int64)
    pal = np.asarray(p.getpalette(), np.uint8).reshape(-1, 3)
    return idx, pal


def _write(tmp_path, idx, pal, name="x.png"):
    im = Image.fromarray(idx.astype(np.uint8), "P")
    im.putpalette(pal.ravel().tolist())
    path = str(tmp_path / name)
    im.save(path, optimize=False)
    return path


def _embed(idx, order, rate, seed=1, bits=None):
    rng = np.random.default_rng(seed)
    n = len(order)
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    flat = idx.ravel().copy()
    if bits is None:
        k = int(rate * flat.size)
        pos = rng.choice(flat.size, k, replace=False)
        bits = rng.integers(0, 2, k)
    else:
        pos = np.arange(len(bits))
    flat[pos] = order[np.minimum((rank[flat[pos]] & ~1) | bits, n - 1)]
    return flat.reshape(idx.shape)


def test_clean_palette_not_flagged(tmp_path):
    idx, pal = _quantized()
    rep = SP.analyse(_write(tmp_path, idx, pal))
    assert rep.source is not None and rep.source.kind == "palette"
    assert not rep.flagged
    assert {o.name for o in rep.orders} == {"luminance", "shortest colour path", "palette index"}


@pytest.mark.parametrize("order_name", ["luminance", "shortest colour path", "palette index"])
def test_embedding_found_in_its_order(tmp_path, order_name):
    idx, pal = _quantized()
    order = {"luminance": SP.luminance_order, "shortest colour path": SP.path_order}.get(order_name, lambda p: np.arange(len(p)))(pal)
    rep = SP.analyse(_write(tmp_path, _embed(idx, order, 0.5), pal))
    hit = {o.name: o for o in rep.orders}[order_name]
    assert hit.flagged
    assert 0.35 < hit.rate < 0.7
    assert "embedding" in rep.summary()


def test_full_rate_flagged(tmp_path):
    idx, pal = _quantized(seed=2)
    rep = SP.analyse(_write(tmp_path, _embed(idx, SP.path_order(pal), 1.0), pal))
    assert any(o.flagged and o.name == "shortest colour path" for o in rep.orders)


def test_sequential_text_extracted(tmp_path):
    idx, pal = _quantized(seed=3)
    msg = b"The meeting is moved to Tuesday at the old station. " * 20
    bits = np.unpackbits(np.frombuffer(msg, np.uint8))
    order = SP.path_order(pal)
    path = _write(tmp_path, _embed(idx, order, 0, bits=bits), pal)
    rep = SP.analyse(path)
    plane = {o.name: o for o in rep.orders}["shortest colour path"].plane
    found = SE.search({"P": plane})
    assert found and found[0].kind.startswith("text")
    assert b"meeting" in found[0].head


def test_text_in_unused_entries(tmp_path):
    idx, pal = _quantized(colors=64)
    pal = np.vstack([pal[:64], np.zeros((192, 3), np.uint8)])
    msg = b"hidden in the colour table"
    pal[100 : 100 + 9] = np.frombuffer(msg.ljust(27, b"\0"), np.uint8).reshape(-1, 3)
    rep = SP.analyse(_write(tmp_path, idx, pal))
    assert len(rep.unused) >= 150
    assert any("hidden in the colour" in t for _, t in rep.text)


def test_shuffled_palette_looks_random(tmp_path):
    idx, pal = _quantized()
    rep = SP.analyse(_write(tmp_path, idx, pal))
    assert not rep.random_order
    perm = np.random.default_rng(0).permutation(len(pal))
    newpal = np.zeros_like(pal)
    newpal[perm] = pal
    rep = SP.analyse(_write(tmp_path, perm[idx], newpal, "y.png"))
    assert rep.random_order


def test_true_colour_inputs():
    assert SP.analyse(None, _photo()).source is None  # thousands of colours
    idx, pal = _quantized()
    rgb = pal[idx][..., ::-1].copy()  # BGR, as the GUI passes it
    rep = SP.analyse(None, rgb)
    assert rep.source.kind == "few colours"
    assert [o.name for o in rep.orders] == ["luminance", "shortest colour path"]
    assert not rep.flagged


def test_path_order_is_a_permutation():
    pal = np.random.default_rng(0).integers(0, 256, (200, 3)).astype(np.uint8)
    order = SP.path_order(pal)
    assert sorted(order.tolist()) == list(range(200))
    assert order[0] == int(np.argmin(SP.luminance(pal)))
