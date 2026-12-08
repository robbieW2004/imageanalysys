"""Blind spot maps: where in this image would a tool have caught an edit?

A clean heat map does not prove a clean image: the tool may simply be unable
to see anything in that area (saturated sky, heavy compression, dense
texture). This module measures it for the questioned image itself.

Method:

1. Split the image into square cells of ``cell`` pixels and run the tool on
   the untouched image. Each cell's local contrast is
   ``|mean score - median of its 8 neighbouring cells|``. These contrasts form
   the reference: how much cells stand out from their surroundings when
   nothing was edited (texture edges, sky borders and so on).
2. Plant a synthetic edit (``gui.sherloq_app.bench.forge.EDITS``) in a sparse
   lattice of cells: every ``spacing``th cell in both directions, so planted
   cells never touch and their neighbours stay untouched. Repeat with shifted
   lattices until every cell was edited once (``spacing**2`` runs).
3. A planted cell's detectability is the share of reference contrasts below
   its contrast in the edited run. 1.0 means the edit stands out from its
   surroundings more than any untouched cell does from its own.
4. A cell counts as detected when its detectability exceeds ``1 - alpha``.

Local contrast, not a global ranking, is used because an analyst reads a heat
map locally: a bright blob in a dark area is noticed even when a textured area
elsewhere is bright too. The median of the neighbours is robust to a cell
sitting on the border between two textures. The absolute value matters
because several tools score deviations from the image median, which can make
an edit lower instead of higher.

Combining tools: a cell is caught by the toolset when any tool exceeds
``1 - alpha / k`` for ``k`` tools (Bonferroni), so adding tools does not
inflate the detected area by chance alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

DEFAULT_ALPHA = 0.05


@dataclass
class BlindSpotResult:
    detector: str
    edit: str
    cell: int
    rank: np.ndarray  # (rows, cols) detectability in [0, 1], NaN where not tested

    def detected(self, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
        return np.nan_to_num(self.rank, nan=0.0) > 1 - alpha

    def coverage(self, alpha: float = DEFAULT_ALPHA) -> float:
        """Share of tested cells where the edit would have been found."""
        tested = ~np.isnan(self.rank)
        return float(self.detected(alpha)[tested].mean()) if tested.any() else 0.0


def cell_means(score: np.ndarray, cell: int) -> np.ndarray:
    """Mean of ``score`` in each full ``cell x cell`` block (remainder dropped)."""
    rows, cols = score.shape[0] // cell, score.shape[1] // cell
    s = np.asarray(score, np.float64)[: rows * cell, : cols * cell]
    return s.reshape(rows, cell, cols, cell).mean(axis=(1, 3))


def lattice(rows: int, cols: int, spacing: int, dy: int, dx: int) -> np.ndarray:
    """Bool grid with every ``spacing``th cell set, starting at ``(dy, dx)``."""
    grid = np.zeros((rows, cols), bool)
    grid[dy::spacing, dx::spacing] = True
    return grid


def expand(grid: np.ndarray, cell: int, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, bool)
    big = np.kron(grid, np.ones((cell, cell), bool))
    out[: big.shape[0], : big.shape[1]] = big
    return out


_RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], bool)


def local_contrast(values: np.ndarray) -> np.ndarray:
    """``|value - median of the 8 neighbours|`` per cell (mirrored at borders)."""
    from scipy.ndimage import median_filter

    return np.abs(values - median_filter(values, footprint=_RING, mode="mirror"))


def rank_against_reference(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Share of ``reference`` values strictly below each value."""
    ref = np.sort(np.asarray(reference, np.float64).ravel())
    return np.searchsorted(ref, values, side="left") / max(len(ref), 1)


def blind_spot_map(
    image: np.ndarray,
    run: Callable[[np.ndarray], np.ndarray],
    edit: Callable,
    cell: int = 64,
    spacing: int = 3,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Detectability grid for one tool (``run`` maps an image to a score map)."""
    rows, cols = image.shape[0] // cell, image.shape[1] // cell
    if rows < spacing or cols < spacing or spacing < 2:
        raise ValueError(f"image too small for {cell} px cells at spacing {spacing}")
    rng = np.random.default_rng(seed)
    total = spacing * spacing + 1
    reference = local_contrast(cell_means(run(image), cell))
    if progress:
        progress(1, total)
    rank = np.full((rows, cols), np.nan)
    for i, (dy, dx) in enumerate((dy, dx) for dy in range(spacing) for dx in range(spacing)):
        planted = lattice(rows, cols, spacing, dy, dx)
        edited, _ = edit(image, expand(planted, cell, image.shape[:2]), rng)
        contrast = local_contrast(cell_means(run(edited), cell))
        rank[planted] = rank_against_reference(contrast[planted], reference)
        if progress:
            progress(i + 2, total)
    return rank


def blind_spots(
    image: np.ndarray,
    detectors: Iterable[str],
    edit: str = "noise",
    cell: int = 64,
    spacing: int = 3,
    seed: int = 0,
    progress: Callable[[str, int, int], None] | None = None,
) -> list[BlindSpotResult]:
    """Blind spot maps for several tools from ``bench.detectors.DETECTORS``."""
    from gui.sherloq_app.bench.detectors import DETECTORS
    from gui.sherloq_app.bench.forge import EDITS

    out = []
    for name in detectors:
        det = DETECTORS[name]

        def run(img, det=det):
            return det.run(img)[0]

        def step(i, n, name=name):
            if progress:
                progress(name, i, n)

        rank = blind_spot_map(image, run, EDITS[edit], cell, spacing, seed, step)
        out.append(BlindSpotResult(name, edit, cell, rank))
    return out


def combined(results: list[BlindSpotResult], alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Cells caught by at least one tool at the Bonferroni level ``alpha / k``."""
    k = len(results)
    return np.any([r.detected(alpha / k) for r in results], axis=0)
