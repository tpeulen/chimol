"""Lines: the per-bond wireframe, one midpoint-split segment per bond.

PyMOL's ``lines``, moved out of the scene builder and registered like any
plugin representation. Each half takes its own atom's colour -- which is how
element identity is read off a wireframe -- and the geometry module
(``bond_line_segments``) already speaks that dialect; the builder's job is
the bond list, its scope, and the colours.
"""
from __future__ import annotations

import numpy as np

from ...geometry.wireframe import bond_line_segments
from ...render.scene import Geometry, SceneObject

from .common import atom_colors, scoped_bonds, side_chain_filtered


def build_lines(ctx) -> list[SceneObject]:
    """Build the ``lines`` scene object for one object."""
    cfg = ctx.display("sticks")
    pts = ctx.all_atom_coords
    if pts is None:
        return []
    pts = np.asarray(pts, dtype=float)

    bonds = np.asarray(ctx.viewer.bond_list(), dtype=int)
    if bonds.ndim != 2 or bonds.shape[0] == 0:
        return []
    ok = (
        (bonds[:, 0] >= 0) & (bonds[:, 0] < pts.shape[0])
        & (bonds[:, 1] >= 0) & (bonds[:, 1] < pts.shape[0])
        & (bonds[:, 0] != bonds[:, 1])
    )
    bonds = bonds[ok]
    if bonds.shape[0] == 0:
        return []

    bonds = scoped_bonds(ctx, bonds)
    bonds = side_chain_filtered(ctx, bonds)
    if bonds.shape[0] == 0:
        return []

    verts, cols = bond_line_segments(pts, bonds, atom_colors(ctx, pts.shape[0]))
    if verts.shape[0] == 0:
        return []
    return [
        SceneObject(
            id="lines",
            geometry=Geometry(
                kind="line",
                positions=verts,
                colors=cols,
                meta={"width": float(cfg.get("width", 2.0))},
            ),
            render_mode="opaque",
        )
    ]


__all__ = ["build_lines"]
