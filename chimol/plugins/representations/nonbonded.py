"""Nonbonded: crosses on the atoms no bond reaches.

PyMOL's ``nonbonded``, moved out of the scene builder. Without it, waters
and ions disappear from a wireframe view -- which is why PyMOL pairs it with
``lines``, and why the two moved here together.
"""
from __future__ import annotations

import numpy as np

from ...geometry.wireframe import nonbonded_crosses, unbonded_mask
from ...render.scene import Geometry, SceneObject

from .common import atom_colors


def build_nonbonded(ctx) -> list[SceneObject]:
    """Build the ``nonbonded`` scene object for one object."""
    pts = ctx.all_atom_coords
    if pts is None:
        return []
    pts = np.asarray(pts, dtype=float)
    n_atoms = pts.shape[0]

    bonds = np.asarray(ctx.viewer.bond_list(), dtype=int)
    mask = unbonded_mask(n_atoms, bonds)
    # A scoped ``nonbonded`` (``show nonbonded, sele``) draws crosses only on
    # the masked atoms; ``None`` means no scoping -- every unbonded atom.
    rows = ctx.viewer.drawable_rows(ctx.rep.mask, n_atoms)
    if rows is not None:
        mask = mask & np.asarray(rows, dtype=bool)
    if not mask.any():
        return []

    scale = float(ctx.viewer.scale_factor or 1.0)
    verts, cols = nonbonded_crosses(
        pts[mask],
        atom_colors(ctx, n_atoms)[mask],
        size=float(ctx.display("balls").get("nonbonded_size", 0.25)) * scale,
    )
    if verts.shape[0] == 0:
        return []
    return [
        SceneObject(
            id="nonbonded",
            geometry=Geometry(
                kind="line", positions=verts, colors=cols,
                meta={"width": 1.5},
            ),
            render_mode="opaque",
        )
    ]


__all__ = ["build_nonbonded"]
