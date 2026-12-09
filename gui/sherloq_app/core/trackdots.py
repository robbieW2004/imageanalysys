"""Printer tracking dots: the yellow Machine Identification Code of colour laser printers.

Most colour laser printers and copiers print a faint pattern of yellow dots
over every page, invisible to the eye on white paper, which encodes the
printer's serial number and often the date and time of printing. The pattern
is a small grid of dots repeated all over the page (T. Richter, S. Escher,
D. Schoenfeld, T. Strufe, "Forensic Analysis and Anonymisation of Printed
Documents", ACM IH&MMSec 2018, describe the known patterns and the DEDA
tool; the Electronic Frontier Foundation decoded the Xerox DocuColor pattern
in 2005).

Method, on a scan (best 300 dpi or more, colour, no colour correction that
removes faint yellow):

* yellow evidence per pixel, (R + G) / 2 - B, minus its local background, on
  paper (bright) areas only; dots are its small local peaks above the noise,
  larger yellow areas (highlighter, pictures) are left out;
* the dots of a tracking pattern sit on a regular lattice: the two most
  frequent displacements between neighbouring dots give the lattice vectors,
  refined by least squares, and every dot gets integer lattice coordinates;
* the occupied lattice cells repeat with a period (the pattern is printed
  over and over): the repeat is found by autocorrelation of the occupancy
  and all repeats are folded into one tile by majority vote, which removes
  dots lost under text and stray yellow specks;
* the tile is tried as a Xerox DocuColor pattern (15 x 8 dots, odd parity in
  every row and column, EFF decoder) in every orientation and offset; a
  window that passes all parity checks is decoded into minute, hour, day,
  month, year and serial number. Other patterns are shown, not decoded.
  Parity fixes the reading up to a mirror image (a grid read left to right
  reversed passes the same checks), so unmirrored readings are tried first:
  a scan that was itself mirrored decodes wrongly.

No Qt dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

PAPER = 0.6  # paper: brighter than this share of the white level in R and G
K_NOISE = 5.0  # dot peak above this many noise sd
K_CELL = 3.0  # once the lattice is known, a cell holds a dot above this many sd
MIN_DOTS = 30
FIT = 0.3  # lattice residual below this share of the pitch: on the lattice
MIN_Z = 8.0  # dots on the lattice above chance (binomial z score) for a pattern
MAX_TILE = 40  # largest repeat searched, lattice cells


@dataclass
class DocuColor:
    minute: int
    hour: int
    day: int
    month: int
    year: int
    serial: str
    column15: int
    corrected: int  # parity bits that had to be repaired (0 = every check passed as read)

    def describe(self) -> str:
        months = ["(no month)", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        month = months[self.month] if 0 <= self.month <= 12 else f"(invalid month {self.month})"
        day = str(self.day) if 1 <= self.day <= 31 else "(no day)" if self.day == 0 else f"(invalid day {self.day})"
        return f"printed {day} {month} {self.year} at {self.hour:02d}:{self.minute:02d}, printer serial number {self.serial}"


@dataclass
class TrackingDots:
    shape: tuple[int, int]
    dpi: float | None
    yellow: np.ndarray  # enhanced yellow evidence, uint8, for display
    dots: np.ndarray  # (n, 2) x, y of the detected dots
    on_lattice: np.ndarray  # bool per dot
    v1: np.ndarray | None = None  # lattice vectors (pixels)
    v2: np.ndarray | None = None
    origin: np.ndarray | None = None
    repeat: tuple[tuple[int, int], tuple[int, int]] | None = None  # repeat vectors in lattice cells
    tile: np.ndarray | None = None  # folded occupancy (rows along v2, columns along v1)
    support: np.ndarray | None = None  # per tile cell, share of repeats that had a dot
    docucolor: DocuColor | None = None
    window: tuple[int, int, int, bool] | None = None  # row, column, rotation, flipped of the decoded 8 x 15 window
    notes: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.v1 is not None

    def pitch_mm(self) -> tuple[float, float] | None:
        if self.v1 is None or not self.dpi:
            return None
        f = 25.4 / self.dpi
        return float(np.linalg.norm(self.v1) * f), float(np.linalg.norm(self.v2) * f)

    def summary(self) -> str:
        n = len(self.dots)
        if not self.found:
            text = f"No tracking dot pattern found ({n} yellow dot candidates"
            text += ", too few for a pattern)." if n < MIN_DOTS else ", not on a regular lattice)."
            text += " The check needs a colour scan of a print, preferably 300 dpi or more, without colour correction."
            return text + (" " + " ".join(self.notes) if self.notes else "")
        share = float(self.on_lattice.mean()) if n else 0.0
        p1, p2 = float(np.linalg.norm(self.v1)), float(np.linalg.norm(self.v2))
        mm = self.pitch_mm()
        size = f" ({mm[0]:.2f} x {mm[1]:.2f} mm)" if mm else ""
        text = (
            f"<b>Yellow tracking dot pattern found</b>: {int(self.on_lattice.sum())} of {n} faint yellow dots ({share:.0%}) sit on a "
            f"regular lattice of {p1:.1f} x {p2:.1f} px{size}, the signature of a colour laser printer or copier."
        )
        if self.repeat is not None and self.tile is not None:
            text += f" The pattern repeats every {self.tile.shape[1]} x {self.tile.shape[0]} lattice cells; the folded tile is shown."
        if self.docucolor is not None:
            text += f" <b>Xerox DocuColor code</b> (all parity checks pass{', after repairing ' + str(self.docucolor.corrected) + ' bit(s)' if self.docucolor.corrected else ''}): {self.docucolor.describe()}."
        else:
            text += " The tile does not read as a Xerox DocuColor pattern (15 x 8 with parity); other manufacturers' patterns are shown but not decoded."
        return text + (" " + " ".join(self.notes) if self.notes else "")


def yellow_evidence(image: np.ndarray, dot_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Yellow minus its local background, and the paper mask."""
    b, g, r = (image[..., i].astype(np.float32) for i in range(3))
    y = (r + g) / 2 - b
    k = max(3, int(round(dot_px * 4)) | 1)
    bg = cv.medianBlur(np.clip(y + 128, 0, 255).astype(np.uint8), min(k, 255)).astype(np.float32) - 128
    white = float(np.percentile(np.minimum(r, g), 99))
    paper = (np.minimum(r, g) >= PAPER * white)
    e = max(3, int(round(dot_px * 3)) | 1)  # away from text edges, whose colour fringes look yellow
    paper = cv.erode(paper.astype(np.uint8), np.ones((e, e), np.uint8)) > 0
    return y - bg, paper


def find_dots(image: np.ndarray, dpi: float | None):
    """(n, 2) dot centres (x, y), the display map, the paper mask (where a dot
    could be seen) and the smoothed evidence with its median and noise sd."""
    dot_px = 0.1 / 25.4 * (dpi or 600)  # tracking dots are about 0.1 mm
    ev, paper = yellow_evidence(image, max(dot_px, 1.0))
    if paper.sum() < 1000:
        return np.zeros((0, 2)), np.zeros(image.shape[:2], np.uint8), paper, np.zeros(paper.shape, np.float32), 0.0, 1.0
    r = max(2, int(round(2 * dot_px)))
    sm = cv.GaussianBlur(ev, (0, 0), max(0.6, dot_px / 2))
    vals = sm[paper]
    med = float(np.median(vals))
    sd = max(float(1.4826 * np.median(np.abs(vals - med))), 0.6)  # flat paper after JPEG: the deviation can be 0
    disp = np.clip((ev - med) / (12 * sd) * 255, 0, 255).astype(np.uint8)
    disp[~paper] = 0
    sm += np.random.default_rng(0).uniform(0, 1e-3, sm.shape).astype(np.float32)  # break ties on plateaus
    peak = (sm == cv.dilate(sm, np.ones((2 * r + 1, 2 * r + 1), np.uint8))) & (sm > med + K_NOISE * sd) & paper
    # leave out large yellow areas: the blob at half the peak height must be small
    strong = (sm > med + 2.5 * sd) & paper
    n, labels, stats, _ = cv.connectedComponentsWithStats(strong.astype(np.uint8), connectivity=8)
    max_area = max(12, int(np.pi * (3 * dot_px) ** 2))
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv.CC_STAT_AREA] <= max_area
    keep = peak & small[labels]
    ys, xs = np.nonzero(keep)
    return np.stack([xs, ys], 1).astype(np.float64), disp, paper, sm, med, sd


def _modes(d: np.ndarray, bin_px: float) -> list[tuple[np.ndarray, int]]:
    """Most frequent displacement vectors (folded to one half plane)."""
    d = d.copy()
    flip = (d[:, 1] < 0) | ((d[:, 1] == 0) & (d[:, 0] < 0))
    d[flip] *= -1
    q = np.round(d / bin_px).astype(np.int64)
    keys, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)
    out = []
    for k in order[:20]:
        c = keys[k] * bin_px
        sel = np.linalg.norm(d - c, axis=1) <= 1.5 * bin_px
        v = d[sel].mean(0)
        sel = np.linalg.norm(d - v, axis=1) <= 1.5 * bin_px
        out.append((d[sel].mean(0), int(sel.sum())))
    out.sort(key=lambda m: -m[1])
    return out


def fit_lattice(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Lattice vectors v1, v2, origin, integer coordinates (n, 2) and an on lattice mask."""
    n = len(pts)
    if n < MIN_DOTS:
        return None
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    dist, idx = tree.query(pts, k=min(9, n))
    nn = np.median(dist[:, 1])
    if not np.isfinite(nn) or nn <= 0:
        return None
    disp = (pts[idx[:, 1:]] - pts[:, None]).reshape(-1, 2)
    modes = _modes(disp, max(1.0, nn * 0.2))
    if not modes:
        return None
    # v1: the shortest of the frequent displacements; v2: the shortest frequent one not parallel to it
    top = [m for m in modes if m[1] >= modes[0][1] * 0.25]
    top.sort(key=lambda m: np.linalg.norm(m[0]))
    v1 = top[0][0]
    v2 = None
    for v, _ in top[1:]:
        c = abs(v1[0] * v[1] - v1[1] * v[0]) / (np.linalg.norm(v1) * np.linalg.norm(v))
        if c > 0.5:
            v2 = v
            break
    if v2 is None:
        return None
    # origin: a dot near the centre with lattice neighbours at +v1 and +v2
    tol = FIT * min(np.linalg.norm(v1), np.linalg.norm(v2))
    has = (tree.query(pts + v1)[0] < tol) & (tree.query(pts + v2)[0] < tol)
    if not has.any():
        return None
    centre = np.median(pts, 0)
    cand = np.flatnonzero(has)
    origin = pts[cand[np.argmin(np.linalg.norm(pts[cand] - centre, axis=1))]].copy()
    # refine outwards: integer coordinates of the dots within a growing radius, then least squares
    pitch = max(np.linalg.norm(v1), np.linalg.norm(v2))
    for radius in (4, 8, 16, 32, 64, 128, np.inf):
        B = np.stack([v1, v2], 1)
        near = np.linalg.norm(pts - origin, axis=1) <= radius * pitch
        ij = np.round(np.linalg.solve(B, (pts[near] - origin).T).T)
        res = pts[near] - (origin + ij @ B.T)
        ok = np.linalg.norm(res, axis=1) < tol
        if ok.sum() < 6:
            continue
        A = np.column_stack([np.ones(int(ok.sum())), ij[ok]])
        sol, *_ = np.linalg.lstsq(A, pts[near][ok], rcond=None)
        origin, v1, v2 = sol[0], sol[1], sol[2]
    B = np.stack([v1, v2], 1)
    ij = np.round(np.linalg.solve(B, (pts - origin).T).T).astype(np.int64)
    res = pts - (origin + ij @ B.T)
    ok = np.linalg.norm(res, axis=1) < FIT * min(np.linalg.norm(v1), np.linalg.norm(v2))
    return v1, v2, origin, ij, ok


def find_repeat(occ: np.ndarray, vis: np.ndarray | None = None) -> tuple[tuple[int, int], tuple[int, int], np.ndarray, np.ndarray] | None:
    """Repeat vectors of the occupancy grid (rows along v2, columns along v1)
    and the folded tile with its support (share of visible repeats with a
    dot). ``vis`` marks the cells that could show a dot; by default all."""
    occ = occ.astype(np.float32)
    H, W = occ.shape
    if W < 4 or H < 4:
        return None
    m = occ - occ.mean()
    F = np.fft.fft2(m, s=(2 * H, 2 * W))
    ac = np.real(np.fft.ifft2(F * np.conj(F)))
    # overlap normalisation
    ones = np.fft.fft2(np.ones((H, W)), s=(2 * H, 2 * W))
    ov = np.real(np.fft.ifft2(ones * np.conj(ones)))
    with np.errstate(divide="ignore", invalid="ignore"):
        acn = np.where(ov > 0.3 * H * W, ac / np.maximum(ov, 1), -np.inf)
    acn[0, 0] = -np.inf
    cands = []
    for dy in range(-min(MAX_TILE, H - 1), min(MAX_TILE, H - 1) + 1):
        for dx in range(0, min(MAX_TILE, W - 1) + 1):
            if dx == 0 and dy <= 0:
                continue
            v = acn[dy % (2 * H), dx % (2 * W)]
            if np.isfinite(v):
                cands.append((v, dx, dy))
    if not cands:
        return None
    cands.sort(reverse=True)
    best = cands[0][0]
    if best <= 0.5 * float(occ.var()):
        return None
    strong = [(dx, dy) for v, dx, dy in cands if v >= 0.7 * best]
    strong.sort(key=lambda t: t[0] ** 2 + t[1] ** 2)
    r1 = strong[0]
    r2 = None
    for t in strong[1:]:
        if r1[0] * t[1] - r1[1] * t[0] != 0:
            r2 = t
            break
    if r2 is None:
        return None
    # make r1 the more horizontal, both positive where possible
    if abs(r1[1]) > abs(r2[1]):
        r1, r2 = r2, r1
    if r2[1] < 0:
        r2 = (-r2[0], -r2[1])
    det = r1[0] * r2[1] - r1[1] * r2[0]
    if det == 0 or abs(det) > MAX_TILE * MAX_TILE:
        return None
    # fold: tile coordinates by reducing each cell into the parallelogram of r1, r2 (axis aligned when r1, r2 are)
    Tx, Ty = abs(r1[0]), abs(r2[1])
    if r1[1] != 0 or r2[0] != 0:
        # sheared repeats: fold along the lattice anyway with the bounding periods
        Tx, Ty = max(abs(r1[0]), 1), max(abs(det) // max(abs(r1[0]), 1), 1)
    ys, xs = np.mgrid[0:H, 0:W]
    # remove the shear of r2 per repeat row
    k = ys // Ty
    tx = (xs - k * r2[0]) % Tx
    ty = ys % Ty
    tot = np.zeros((Ty, Tx))
    hit = np.zeros((Ty, Tx))
    vis = np.ones((H, W), bool) if vis is None else vis | (occ > 0)
    np.add.at(tot, (ty.ravel(), tx.ravel()), vis.ravel().astype(float))
    np.add.at(hit, (ty.ravel(), tx.ravel()), occ.ravel())
    support = hit / np.maximum(tot, 1)
    tile = support >= 0.5
    return r1, r2, tile, support


def _parity_errors(g: np.ndarray) -> tuple[list[int], list[int]]:
    """DocuColor parity on an 8 x 15 grid (row 0 = parity row, column 0 = parity column):
    rows 1..7 and every column must hold an odd number of dots."""
    rows = [r for r in range(1, 8) if g[r].sum() % 2 == 0]
    cols = [c for c in range(15) if g[:, c].sum() % 2 == 0]
    return rows, cols


def decode_docucolor(tile: np.ndarray) -> tuple[DocuColor, tuple[int, int, int, bool]] | None:
    """Every 8 x 15 window of the (cyclic) tile in every orientation; the first
    whose parity holds (at most one repaired bit) is decoded. In the window,
    row 0 is the parity row (EFF row 7) and rows 1..7 carry weights 64..1;
    column 0 is the parity column (EFF column 1)."""
    best = None
    for flip in (False, True):
        t0 = tile[:, ::-1] if flip else tile
        for rot in range(4):
            t = np.rot90(t0, rot)
            H, W = t.shape
            if H < 8 or W < 15:
                continue
            for r0 in range(H):
                for c0 in range(W):
                    g = np.take(np.take(t, np.arange(r0, r0 + 8) % H, 0), np.arange(c0, c0 + 15) % W, 1).astype(int)
                    if g.sum() < 10:
                        continue
                    rows, cols = _parity_errors(g)
                    fixes = 0
                    if len(rows) == 1 and len(cols) == 1:
                        g = g.copy()
                        g[rows[0], cols[0]] ^= 1
                        fixes = 1
                    elif rows or cols:
                        continue
                    if best is None or fixes < best[0]:
                        best = (fixes, g, (r0, c0, rot, flip))
                    if fixes == 0:
                        break
                if best is not None and best[0] == 0:
                    break
            if best is not None and best[0] == 0:
                break
        if best is not None and best[0] == 0:
            break
    if best is None:
        return None
    fixes, g, where = best
    weights = 2 ** np.arange(6, -1, -1)

    def col(c):  # EFF column numbers 1..15
        return int((g[1:8, c - 1] * weights).sum())

    year = col(8)
    year += 2000 if year < 70 or year > 99 else 1900
    serial = "%02d%02d%02d" % (col(13), col(12), col(11))
    if col(14):
        serial = "%02d" % col(14) + serial
    return DocuColor(col(2), col(5), col(6), col(7), year, serial, col(15), fixes), where


def analyse(image: np.ndarray, dpi: float | None = None) -> TrackingDots:
    if image.ndim != 3 or image.shape[2] < 3:
        res = TrackingDots(image.shape[:2], dpi, np.zeros(image.shape[:2], np.uint8), np.zeros((0, 2)), np.zeros(0, bool))
        res.notes.append("Tracking dots are yellow: the check needs a colour scan.")
        return res
    image = image[..., :3]
    pts, disp, paper, sm, med, sd = find_dots(image, dpi)
    res = TrackingDots(image.shape[:2], dpi, disp, pts, np.zeros(len(pts), bool))
    fit = fit_lattice(pts)
    if fit is None:
        return res
    v1, v2, origin, ij, ok = fit
    res.on_lattice = ok
    # on the lattice far more often than scattered points would be by chance
    cell = abs(v1[0] * v2[1] - v1[1] * v2[0])
    p0 = min(0.9, np.pi * (FIT * min(np.linalg.norm(v1), np.linalg.norm(v2))) ** 2 / max(cell, 1e-9))
    n = len(ok)
    z = (ok.sum() - n * p0) / np.sqrt(n * p0 * (1 - p0))
    if ok.sum() < MIN_DOTS or z < MIN_Z:
        return res
    # the more horizontal vector first
    if abs(v1[0]) < abs(v2[0]):
        v1, v2 = v2, v1
        ij = ij[:, ::-1]
    if v1[0] < 0:
        v1 = -v1
        ij[:, 0] = -ij[:, 0]
    if v2[1] < 0:
        v2 = -v2
        ij[:, 1] = -ij[:, 1]
    res.v1, res.v2, res.origin = v1, v2, origin
    # every lattice cell over the image: visible (on paper) and dotted (evidence above a lower threshold)
    H, W = paper.shape
    B = np.stack([v1, v2], 1)
    corners = np.linalg.solve(B, (np.array([[0, 0], [W, 0], [0, H], [W, H]], float) - origin).T).T
    i0, j0 = np.floor(corners.min(0)).astype(int)
    i1, j1 = np.ceil(corners.max(0)).astype(int)
    J, I = np.mgrid[j0 : j1 + 1, i0 : i1 + 1]
    x = np.round(origin[0] + I * v1[0] + J * v2[0]).astype(int)
    y = np.round(origin[1] + I * v1[1] + J * v2[1]).astype(int)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    vis = np.zeros(I.shape, bool)
    val = np.full(I.shape, -np.inf, np.float32)
    peak = cv.dilate(sm, np.ones((3, 3), np.uint8))
    vis[inside] = paper[y[inside], x[inside]]
    val[inside] = peak[y[inside], x[inside]]
    occ = vis & (val > med + K_CELL * sd)
    rows = np.flatnonzero(vis.any(1))
    cols = np.flatnonzero(vis.any(0))
    if rows.size < 4 or cols.size < 4:
        return res
    occ = occ[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    vis = vis[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    rep = find_repeat(occ, vis)
    if rep is None:
        res.notes.append("No repeat of the pattern found: the scanned area may hold less than two repeats.")
        return res
    r1, r2, tile, support = rep
    res.repeat, res.tile, res.support = (r1, r2), tile, support
    dec = decode_docucolor(tile)
    if dec is not None:
        res.docucolor, res.window = dec
    return res
