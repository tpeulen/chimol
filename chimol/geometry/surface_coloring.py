"""Colour a surface by geometry or by a map.

ChimeraX's ``color radial|cylindrical|height`` and ``color byattribute``-by-
map: each surface vertex gets a value -- its distance from a centre, from an
axis, its height along an axis, or a density map sampled where it is -- and
the value is ramped through a palette over a range (the data's own when not
given). Geometry in, colours out; the scene builder applies it after a
surface's colours are interpolated from its atoms.

Positions are in whatever frame the caller uses consistently; distances are
divided by ``unit`` (the scene's units per angstrom) so a range is written in
angstroms.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

MODES = ("radial", "cylindrical", "height", "map")


def trilinear(values: np.ndarray, origin, step, points: np.ndarray,
              outside: float = np.nan) -> np.ndarray:
    """Sample a map at world ``points`` (``(n, 3)``), trilinearly.

    ``values`` is indexed ``[x, y, z]`` with voxel ``i`` at ``origin + i *
    step``; points outside the grid get ``outside``.
    """
    v = np.asarray(values, dtype=np.float64)
    f = (np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)) \
        / np.asarray(step, dtype=np.float64)
    shape = np.array(v.shape)
    inside = np.all((f >= 0.0) & (f <= shape - 1), axis=1)
    f = np.clip(f, 0.0, shape - 1.000001)
    i0 = np.floor(f).astype(np.intp)
    t = f - i0
    i1 = np.minimum(i0 + 1, shape - 1)
    out = np.zeros(len(f))
    for dx in (0, 1):
        wx = t[:, 0] if dx else 1.0 - t[:, 0]
        ix = i1[:, 0] if dx else i0[:, 0]
        for dy in (0, 1):
            wy = t[:, 1] if dy else 1.0 - t[:, 1]
            iy = i1[:, 1] if dy else i0[:, 1]
            for dz in (0, 1):
                wz = t[:, 2] if dz else 1.0 - t[:, 2]
                iz = i1[:, 2] if dz else i0[:, 2]
                out += wx * wy * wz * v[ix, iy, iz]
    out[~inside] = outside
    return out


def vertex_values(spec: dict, positions: np.ndarray, *, unit: float = 1.0,
                  sample=None) -> Optional[np.ndarray]:
    """One value per vertex for ``spec`` (``{"mode": ..., ...}``), or ``None``."""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if p.size == 0:
        return None
    mode = str(spec.get("mode", "")).lower()
    centre = np.asarray(spec.get("center") if spec.get("center") is not None
                        else p.mean(axis=0), dtype=np.float64)
    axis = np.asarray(spec.get("axis") or (0.0, 0.0, 1.0), dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    rel = p - centre
    if mode == "radial":
        return np.linalg.norm(rel, axis=1) / unit
    if mode == "cylindrical":
        along = rel @ axis
        return np.linalg.norm(rel - along[:, None] * axis, axis=1) / unit
    if mode == "height":
        return (rel @ axis) / unit
    if mode == "map" and sample is not None:
        return sample(p)
    return None


def ramp(values: np.ndarray, palette: str = "", value_range=None,
         fallback: Optional[np.ndarray] = None) -> np.ndarray:
    """``(n, 4)`` colours: ``values`` through ``palette`` over ``value_range``.

    A NaN value (a vertex outside the map) keeps its ``fallback`` colour.
    """
    from ..analysis.spectrum import palette_colors  # noqa: PLC0415
    from ..core.colors import as_rgba  # noqa: PLC0415

    vals = np.asarray(values, dtype=np.float64)
    names = palette_colors(palette or "red_white_blue")
    stops = np.array([as_rgba(name) for name in names], dtype=np.float64)
    finite = np.isfinite(vals)
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
    elif finite.any():
        lo, hi = float(vals[finite].min()), float(vals[finite].max())
    else:
        lo, hi = 0.0, 1.0
    span = hi - lo if hi != lo else 1.0
    x = np.clip((np.where(finite, vals, lo) - lo) / span, 0.0, 1.0)
    knots = np.linspace(0.0, 1.0, len(stops))
    out = np.column_stack([np.interp(x, knots, stops[:, k]) for k in range(4)])
    if fallback is not None and (~finite).any():
        out[~finite] = np.asarray(fallback, dtype=np.float64)[~finite]
    return out


def within(points: np.ndarray, centres: np.ndarray, distance: float,
           chunk: int = 8192) -> np.ndarray:
    """Which ``points`` lie within ``distance`` of any of ``centres`` (``volume_zone``).

    A uniform grid of cell ``distance`` holds the centres; each point asks
    its own cell and the 26 around it.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(len(p), dtype=bool)
    if len(p) == 0 or len(c) == 0 or distance <= 0:
        return out
    cell = float(distance)
    keys = np.floor(c / cell).astype(np.int64)
    table: dict = {}
    for i, k in enumerate(map(tuple, keys)):
        table.setdefault(k, []).append(i)
    pk = np.floor(p / cell).astype(np.int64)
    r2 = distance * distance
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    order = np.lexsort((pk[:, 2], pk[:, 1], pk[:, 0]))
    sorted_keys = pk[order]
    breaks = np.flatnonzero(np.any(np.diff(sorted_keys, axis=0) != 0, axis=1)) + 1
    for group in np.split(order, breaks):
        k = tuple(pk[group[0]])
        near = [j for o in offsets
                for j in table.get((k[0] + o[0], k[1] + o[1], k[2] + o[2]), ())]
        if not near:
            continue
        d = p[group][:, None, :] - c[near][None, :, :]
        out[group] = (np.einsum("ijk,ijk->ij", d, d) <= r2).any(axis=1)
    return out


__all__ = ["MODES", "ramp", "trilinear", "vertex_values", "within"]
