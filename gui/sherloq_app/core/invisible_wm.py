"""Invisible watermark of the DWT DCT kind used by Stable Diffusion.

Stable Diffusion's reference scripts and the diffusers SDXL pipeline mark
every image they save with the open source invisible-watermark package
(ShieldMnt), method 'dwtDct':

* the BGR image is converted to YUV (OpenCV) and the U channel (scale 36;
  Y has scale 0 and is skipped, V is never visited) is reduced to the LL band
  of a one level Haar wavelet transform;
* the LL band is cut into 4 x 4 blocks in raster order; block k carries bit
  k mod L of an L bit message;
* in each block, the coefficient (other than the first) of largest magnitude
  is quantized: |v| becomes (|v| // 36 + 0.25 + 0.5 * bit) * 36, so its
  remainder modulo 36 is 9 for a 0 and 27 for a 1;
* the decoder reads every block's bit from that remainder (above 18: 1) and
  averages the blocks of each message bit.

Known messages: Stability AI's generative-models and diffusers' SDXL
watermarker embed the 48 bits 0xB3EC907BB19E; the CompVis Stable Diffusion
v1 txt2img script embeds the bytes "StableDiffusionV1".

Here the votes are tested statistically: in an unmarked image each bit's
votes scatter around the image's overall share of ones, in a marked image
they agree. A known message is matched by a two proportion z test (blocks
that carry its ones against those that carry its zeros), which holds even
when single bits read wrong. Every message length from 8 to 256 bits is scored (the z score
of each bit's agreement, averaged over the bits); the shortest length close
to the best score is the message length, its bits are read and compared with
the known messages. The mark survives lossless saving and mild JPEG; resizing,
rotation and heavy compression remove it; crops are found by searching every
grid offset and the row shift a crop leaves, for the known messages only, and other watermark methods (dwtDctSvd, rivaGan, Stable
Signature, SynthID) are not detected.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

SCALE = 36.0
BLOCK = 4
MIN_LEN, MAX_LEN = 8, 256
MIN_SIDE = 256  # the package refuses images under 256 x 256 pixels
FOUND_Z = 6.0  # mean |z| over the message bits for a watermark
NEAR = 0.8  # shortest length whose score is within this share of the best
MATCH_Z = 8.0  # a known message's votes separate its ones from its zeros by this z score
CROP_Z = 10.0  # the same after searching every crop offset, when the quantization residue confirms the offset
CROP_Z_ALONE = 20.0  # without that confirmation (64 offsets x L row shifts x L phases: clean images reach about 16)
RESIDUE_TOL = 2.0  # a block's largest value counts as quantized when its remainder lies this close to 9 or 27
RESIDUE_MIN = 0.05  # excess share of quantized blocks on the matched grid over the other 63 grids (clean: under 0.03)

SDXL_BITS = [int(b) for b in bin(0b101100111110110010010000011110111011000110011110)[2:]]
SD1_BITS = [int(b) for b in np.unpackbits(np.frombuffer(b"StableDiffusionV1", np.uint8))]
KNOWN = {
    "Stable Diffusion XL (Stability AI generative-models, diffusers)": SDXL_BITS,
    "Stable Diffusion v1 (CompVis txt2img: 'StableDiffusionV1')": SD1_BITS,
}


@dataclass
class WatermarkCheck:
    shape: tuple[int, int]
    blocks: int
    share: float  # share of blocks voting 1
    scores: dict[int, float] = field(default_factory=dict)  # message length -> mean |z|
    length: int | None = None
    bits: np.ndarray | None = None
    agreement: np.ndarray | None = None  # per bit, share of blocks agreeing with the read bit
    known: list[tuple[str, int, int, float]] = field(default_factory=list)  # (name, wrong bits, length, match z) per known message
    notes: list[str] = field(default_factory=list)
    cropped: tuple[str, float, int, int] | None = None  # (known message, z, offset y, offset x) found only after a crop search
    residue: np.ndarray | None = None  # 8 x 8 share of quantized blocks per grid offset
    residue_offset: tuple[int, int] = (0, 0)

    @property
    def found(self) -> bool:
        return self.length is not None

    @property
    def match(self) -> tuple[str, int, int, float] | None:
        good = [k for k in self.known if k[3] >= MATCH_Z]
        return max(good, key=lambda k: k[3]) if good else None

    def text(self) -> str:
        if self.bits is None or self.length is None or self.length % 8:
            return ""
        data = np.packbits(self.bits.astype(np.uint8)).tobytes()
        return "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in data)

    def summary(self) -> str:
        if self.notes and not self.blocks:
            return " ".join(self.notes)
        best = max(self.scores.items(), key=lambda kv: kv[1]) if self.scores else (0, 0.0)
        if self.cropped is not None:
            name, z, oy, ox = self.cropped
            return (
                f"<b>Invisible watermark found: {name}</b>, in a cropped image (z {z:.0f} after searching every crop offset; "
                f"the block grid starts {oy} px down and {ox} px across, so the original lost {(8 - oy) % 8} + 8k rows and "
                f"{(8 - ox) % 8} + 8k columns at the top left, or its width changed). The image was saved by that software and then cropped."
            )
        if not self.found:
            text = (
                f"<b>No DWT DCT watermark found</b>: the {self.blocks:,} blocks' votes do not agree for any message length "
                f"(best mean z {best[1]:.1f} at {best[0]} bits, {FOUND_Z:g} needed). Resizing, cropping off the 8 pixel grid, "
                "rotation or heavy JPEG remove this mark; other watermark methods are not covered."
            )
        else:
            bits = "".join(str(int(b)) for b in self.bits)
            text = (
                f"<b>Invisible watermark found</b> (invisible-watermark dwtDct): a {self.length} bit message repeated over "
                f"{self.blocks:,} blocks (mean z of the bits {self.scores.get(self.length, 0):.1f}).<br>Bits as read: <tt>{bits}</tt>"
            )
            if self.length % 8 == 0:
                hx = np.packbits(self.bits.astype(np.uint8)).tobytes().hex().upper()
                text += f" = 0x{hx}, as text '{self.text()}'"
            m = self.match
            if m is not None:
                text += (
                    f".<br><b>This is the watermark of {m[0]}</b>: the blocks carrying its ones vote differently from those carrying "
                    f"its zeros (z {m[3]:.0f}; {m[1]} of {m[2]} bits read differently). The image was saved by that software, "
                    "normally right after generating it."
                )
            else:
                text += ".<br>The message matches no known generator's; the watermark still shows the image passed through software that marks its output."
        return text + (" " + " ".join(self.notes) if self.notes and self.blocks else "")


def u_plane(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return cv.cvtColor(image, cv.COLOR_BGR2YUV)[..., 1].astype(np.float64)


def block_votes(image: np.ndarray, grid: bool = False) -> np.ndarray:
    """The 0/1 vote of every 4 x 4 block of the U channel's Haar LL band, in
    raster order (or as a 2D grid); ``image`` is BGR or an already converted U plane."""
    u = image if (image.ndim == 2 and image.dtype == np.float64) else u_plane(image)
    h, w = u.shape
    u = u[: h // 4 * 4, : w // 4 * 4]
    # Haar LL (PyWavelets normalisation): sum of each 2 x 2 block / 2
    ll = (u[0::2, 0::2] + u[0::2, 1::2] + u[1::2, 0::2] + u[1::2, 1::2]) / 2
    H, W = ll.shape[0] // BLOCK, ll.shape[1] // BLOCK
    b = ll[: H * BLOCK, : W * BLOCK].reshape(H, BLOCK, W, BLOCK).transpose(0, 2, 1, 3).reshape(H * W, BLOCK * BLOCK)
    pos = np.argmax(np.abs(b[:, 1:]), axis=1) + 1
    val = np.abs(b[np.arange(len(b)), pos])
    v = (np.mod(val, SCALE) > 0.5 * SCALE).astype(np.uint8)
    return v.reshape(H, W) if grid else v


def block_residue(u: np.ndarray) -> float:
    """Share of blocks whose largest LL value lies within RESIDUE_TOL of a
    quantization level (remainder 9 or 27 modulo 36); about 0.2 for an
    unmarked image, much higher on the grid of a losslessly saved mark."""
    h, w = u.shape
    u = u[: h // 4 * 4, : w // 4 * 4]
    ll = (u[0::2, 0::2] + u[0::2, 1::2] + u[1::2, 0::2] + u[1::2, 1::2]) / 2
    H, W = ll.shape[0] // BLOCK, ll.shape[1] // BLOCK
    if H * W == 0:
        return 0.0
    b = ll[: H * BLOCK, : W * BLOCK].reshape(H, BLOCK, W, BLOCK).transpose(0, 2, 1, 3).reshape(H * W, BLOCK * BLOCK)
    pos = np.argmax(np.abs(b[:, 1:]), axis=1) + 1
    r = np.mod(np.abs(b[np.arange(len(b)), pos]), SCALE)
    near = np.minimum(np.abs(r - 0.25 * SCALE), np.abs(r - 0.75 * SCALE))
    return float((near < RESIDUE_TOL).mean())


def residue_grid(u: np.ndarray) -> np.ndarray:
    """block_residue for each of the 64 pixel offsets of the 8 pixel grid."""
    return np.array([[block_residue(u[a:, b:]) for b in range(8)] for a in range(8)])


def residue_excess(grid: np.ndarray, oy: int, ox: int) -> float:
    """How far the grid at (oy, ox) exceeds the median of the other 63."""
    return float(grid[oy, ox] - np.median(np.delete(grid.ravel(), oy * 8 + ox)))


def match_cropped(u: np.ndarray, ref) -> tuple[float, int, int, int, int]:
    """Best match of ``ref`` in a possibly cropped image: every pixel offset of
    the 8 pixel block grid, and for each the raster shift between block rows
    that a crop leaves (bit index of block (i, j) = o + i * d + j mod L).
    Returns (z, offset y, offset x, d, o)."""
    ref = np.asarray(ref, float)
    L = len(ref)
    r = ref - ref.mean()
    best = (0.0, 0, 0, 0, 0)
    for oy in range(8):
        for ox in range(8):
            g = block_votes(u[oy:, ox:], grid=True).astype(float)
            H, W = g.shape
            if H < 2 or W < L // 4:
                continue
            p = g.mean()
            if p in (0.0, 1.0):
                continue
            c = g - p
            # fold every row into L bins by column mod L, then circular correlation with ref per row
            f = np.zeros((H, L))
            np.add.at(f, (np.repeat(np.arange(H), W), np.tile(np.arange(W) % L, H)), c.ravel())
            corr = np.real(np.fft.ifft(np.conj(np.fft.fft(f, axis=1)) * np.fft.fft(r)[None], axis=1))  # corr[i, o] = sum_k f[i,k] r[k+o]
            rows = np.arange(H)[:, None]
            for d in range(L):
                tot = corr[rows, (np.arange(L)[None] + rows * d) % L].sum(0)
                k = int(np.argmax(tot))
                z = tot[k] / np.sqrt(H * W * p * (1 - p) * (r**2).mean())
                if z > best[0]:
                    best = (float(z), oy, ox, d, k)
    return best


def length_scores(votes: np.ndarray, lengths=range(MIN_LEN, MAX_LEN + 1)) -> dict[int, float]:
    n = len(votes)
    p = float(votes.mean())
    if n == 0 or p in (0.0, 1.0):
        return {L: 0.0 for L in lengths}
    idx = np.arange(n)
    out = {}
    for L in lengths:
        cnt = np.bincount(idx % L, minlength=L).astype(float)
        ones = np.bincount(idx % L, weights=votes, minlength=L)
        m = ones / np.maximum(cnt, 1)
        z = (m - p) / np.sqrt(p * (1 - p) / np.maximum(cnt, 1))
        out[L] = float(np.abs(z).mean())
    return out


def bit_means(votes: np.ndarray, L: int) -> np.ndarray:
    idx = np.arange(len(votes)) % L
    return np.bincount(idx, weights=votes, minlength=L) / np.maximum(np.bincount(idx, minlength=L), 1)


def read_bits(votes: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Bits and each bit's mean vote distance from the split. The package's own
    rule (mean vote above 0.5) misreads zeros: quantizing a block's largest
    value down to a remainder of 9 often leaves another value the largest,
    whose remainder votes at random, so zeros average about 0.55 and ones
    about 0.9. The split is placed between the two groups (Otsu)."""
    m = bit_means(votes, L)
    s = np.sort(m)
    best, thr = -1.0, 0.5
    for k in range(1, L):
        a, b = s[:k], s[k:]
        between = k * (L - k) * (a.mean() - b.mean()) ** 2
        if between > best:
            best, thr = between, (s[k - 1] + s[k]) / 2
    bits = (m > thr).astype(np.uint8)
    return bits, np.abs(m - thr)


def match_z(votes: np.ndarray, ref) -> float:
    """Two proportion z score: blocks carrying a 1 of ``ref`` vote 1 more often
    than blocks carrying a 0 (about 0 for an unmarked image)."""
    ref = np.asarray(ref)
    b = ref[np.arange(len(votes)) % len(ref)] == 1
    n1, n0 = int(b.sum()), int((~b).sum())
    if n1 == 0 or n0 == 0:
        return 0.0
    p1, p0 = votes[b].mean(), votes[~b].mean()
    p = votes.mean()
    se = np.sqrt(max(p * (1 - p), 1e-9) * (1 / n1 + 1 / n0))
    return float((p1 - p0) / se)


def analyse(image: np.ndarray) -> WatermarkCheck:
    h, w = image.shape[:2]
    if h * w < MIN_SIDE * MIN_SIDE:
        res = WatermarkCheck((h, w), 0, 0.0)
        res.notes.append("Image smaller than 256 x 256 pixels: the watermark package does not mark such images.")
        return res
    votes = block_votes(image)
    res = WatermarkCheck((h, w), len(votes), float(votes.mean()))
    res.scores = length_scores(votes)
    best = max(res.scores.values())
    for name, ref in KNOWN.items():
        L = len(ref)
        bits, _ = read_bits(votes, L)
        res.known.append((name, int(np.sum(bits != np.asarray(ref))), L, match_z(votes, ref)))
    m = res.match
    u = u_plane(image)
    res.residue = residue_grid(u)
    aligned_ex = residue_excess(res.residue, 0, 0)
    if m is None and FOUND_Z <= best < 2 * FOUND_Z and aligned_ex < RESIDUE_MIN:
        # columns of natural images differ in their statistics: a length that
        # divides the row of blocks then scores without any mark
        L = min(k for k, v in res.scores.items() if v >= NEAR * best)
        res.notes.append(
            f"The votes repeat with a period of {L} blocks (mean z {best:.1f}), but the block values do not sit on the "
            "quantization levels, as they would after marking: taken as image structure, not a watermark."
        )
        best = 0.0
    if m is None and best < FOUND_Z:
        for name, ref in KNOWN.items():
            z, oy, ox, d, o = match_cropped(u, ref)
            ex = residue_excess(res.residue, oy, ox)
            if z >= CROP_Z_ALONE or (z >= CROP_Z and ex >= RESIDUE_MIN):
                res.cropped = (name, z, oy, ox)
                res.residue_offset = (oy, ox)
                res.length = len(ref)
                return res
        k = int(np.argmax(res.residue))
        oy, ox = divmod(k, 8)
        if residue_excess(res.residue, oy, ox) >= 2 * RESIDUE_MIN:
            res.residue_offset = (oy, ox)
            res.notes.append(
                f"The largest block values sit on the 36 step quantization levels far more often on the grid starting {oy} px down "
                f"and {ox} px across ({res.residue[oy, ox]:.0%} against {np.median(res.residue):.0%} elsewhere): a dwtDct mark "
                "may be present whose message could not be read (other scale, or another message layout)."
            )
        return res
    if m is not None:
        L = m[2]
    else:
        L = min(k for k, v in res.scores.items() if v >= NEAR * best)
    res.length = L
    res.bits, res.agreement = read_bits(votes, L)
    return res


def embed(image: np.ndarray, bits, scale: float = SCALE) -> np.ndarray:
    """The package's dwtDct embedding (for tests and simulations): BGR uint8 in and out."""
    bits = [int(b) % 2 for b in bits]
    L = len(bits)
    h, w = image.shape[:2]
    yuv = cv.cvtColor(image, cv.COLOR_BGR2YUV)
    hh, ww = h // 4 * 4, w // 4 * 4
    u = yuv[:hh, :ww, 1].astype(np.float64)
    a, b_, c, d = u[0::2, 0::2], u[0::2, 1::2], u[1::2, 0::2], u[1::2, 1::2]
    ll = (a + b_ + c + d) / 2
    new = ll.copy()
    H, W = ll.shape[0] // BLOCK, ll.shape[1] // BLOCK
    blk = new[: H * BLOCK, : W * BLOCK].reshape(H, BLOCK, W, BLOCK).transpose(0, 2, 1, 3).reshape(H * W, BLOCK * BLOCK)
    pos = np.argmax(np.abs(blk[:, 1:]), axis=1) + 1
    rows = np.arange(len(blk))
    v = blk[rows, pos]
    bit = np.asarray(bits)[rows % L]
    q = (np.abs(v) // scale + 0.25 + 0.5 * bit) * scale
    blk[rows, pos] = np.where(v >= 0, q, -q)
    new[: H * BLOCK, : W * BLOCK] = blk.reshape(H, W, BLOCK, BLOCK).transpose(0, 2, 1, 3).reshape(H * BLOCK, W * BLOCK)
    delta = (new - ll) / 2  # inverse Haar with unchanged detail bands: every pixel of the 2 x 2 moves by delta / 2
    out = u.copy()
    for sl in ((slice(0, None, 2), slice(0, None, 2)), (slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2)), (slice(1, None, 2), slice(1, None, 2))):
        out[sl] += delta
    # the package assigns the float result into the uint8 YUV array (truncation)
    yuv[:hh, :ww, 1] = out.astype(np.int64).astype(np.uint8)
    return cv.cvtColor(yuv, cv.COLOR_YUV2BGR)
