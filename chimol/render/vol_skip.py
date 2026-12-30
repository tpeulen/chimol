"""Empty-space skipping for the volume raymarch.

Each brick gets a coarse grid of **macrocells** -- ``CELL`` voxels a side --
holding the smallest and largest normalised value a sample inside the cell
can take. "Can take": the march samples trilinearly, so a sample near a
cell's face blends in the neighbouring voxels; each voxel's range is first
widened to its 3x3x3 neighbourhood, which makes the cell's range a bound on
every sample the ray can draw inside it.

The march (``vol_ray.wgsl``) then steps over a cell, to the next sample on
its own lattice, when nothing in it can matter:

* composite: the cell's range lies wholly outside ``[v_on, v_off]``, the
  values the transfer function gives any opacity (:func:`opaque_range`);
* MIP: the cell's maximum is no larger than the maximum found so far.

Both are exact -- no sample that could change the pixel is skipped -- so
the picture is the unskipped one. The grid depends on the data alone; the
transfer function enters only through ``[v_on, v_off]``, two numbers per
frame, so moving the Density panel's markers rebuilds nothing.
"""
from __future__ import annotations

import os

import numpy as np

#: Voxels per macrocell side.
CELL = 8

#: ``CHIMOL_VOL_SKIP=0`` turns skipping off (the A/B and the kill switch).
ENABLED = os.environ.get("CHIMOL_VOL_SKIP", "1") != "0"


def _neighbourhood(values: np.ndarray, reduce) -> np.ndarray:
    """``reduce`` (np.minimum/np.maximum) over each voxel's 3x3x3 block."""
    padded = np.pad(values, 1, mode="edge")
    out = values.copy()
    nx, ny, nz = values.shape
    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                out = reduce(out, padded[dx:dx + nx, dy:dy + ny, dz:dz + nz])
    return out


def macrocells(values: np.ndarray, cell: int = CELL) -> np.ndarray:
    """``(cx, cy, cz, 2)`` float32: each cell's (min, max) bound, from a
    brick of normalised values indexed ``[x, y, z]``."""
    v = np.asarray(values, dtype=np.float32)
    lo = _neighbourhood(v, np.minimum)
    hi = _neighbourhood(v, np.maximum)
    cells = [-(-n // cell) for n in v.shape]
    pad = [(0, c * cell - n) for c, n in zip(cells, v.shape)]
    lo = np.pad(lo, pad, mode="edge").reshape(cells[0], cell, cells[1], cell, cells[2], cell)
    hi = np.pad(hi, pad, mode="edge").reshape(cells[0], cell, cells[1], cell, cells[2], cell)
    out = np.empty((*cells, 2), dtype=np.float32)
    out[..., 0] = lo.min(axis=(1, 3, 5))
    out[..., 1] = hi.max(axis=(1, 3, 5))
    # The brick holds half floats; widen by more than their rounding
    # (2^-11 relative) so a stored sample never lies outside its cell's bound.
    slack = 1e-3 * np.abs(out)
    out[..., 0] -= slack[..., 0]
    out[..., 1] += slack[..., 1]
    return out


def opaque_range(alpha: np.ndarray) -> tuple[float, float]:
    """``(v_on, v_off)``: the normalised values a 256-entry alpha ramp
    (0-255) gives any opacity, widened by one entry for the linear filter.

    ``(2, -1)`` -- an empty interval -- when the ramp is transparent
    everywhere.
    """
    a = np.asarray(alpha).reshape(-1)
    # The shader ignores a sample below 0.002 alpha; 1/255 is the first
    # step above it.
    lit = np.flatnonzero(a >= 1)
    if lit.size == 0:
        return 2.0, -1.0
    n = max(a.size - 1, 1)
    # The march clamps a sample into [0, 1] before the lookup, so an end
    # entry that is lit lights everything beyond it.
    v_on = -1e30 if lit[0] <= 1 else (lit[0] - 1) / n
    v_off = 1e30 if lit[-1] >= n - 1 else (lit[-1] + 1) / n
    return v_on, v_off


__all__ = ["CELL", "ENABLED", "macrocells", "opaque_range"]
