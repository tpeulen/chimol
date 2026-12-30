"""Helpers the representation builders share.

The bond-family representations (``sticks``, ``lines``, ``nonbonded``) moved
out of the scene builder into this plugin, and what they used to reach as
scene-builder internals is re-asked here through the public face: the viewer
methods the :class:`~chimol.core.api.ViewerAPI` protocol declares, the
:class:`~chimol.core.services.representations.BuildContext` the scene loop
hands every builder, and the ``analysis`` modules -- which are what a
structure *is*, asked by anything, owned by nobody.

A builder that finds itself reaching past that face into the viewer's
privates should stop and either find the public door or add one in core;
``test_no_private_viewer_reach`` fails the build for exactly that reach.
"""
from __future__ import annotations

import numpy as np

from ...analysis.side_chain_helper import hidden_backbone_bonds
from ...analysis.atom_classes import classify_atoms


def side_chain_filtered(ctx, bonds: np.ndarray) -> np.ndarray:
    """Drop the backbone bonds ``cartoon_side_chain_helper`` hides.

    PyMOL's rule, composed from the same pieces the scene builder's own copy
    uses (see ``RepresentationsMixin._apply_side_chain_helper``): a setting,
    the per-atom cartoon mask, and the analysis module that knows which
    backbone bonds a cartoon covers. A no-op when the setting is off, which
    is the default, and when there is no cartoon to hide under.
    """
    if bonds.size == 0:
        return bonds
    cartoon_cfg = ctx.display("cartoon")
    if not bool(cartoon_cfg.get("side_chain_helper", False)):
        return bonds
    atoms = ctx.atoms
    if atoms is None:
        return bonds
    cartoon = ctx.viewer.cartoon_atom_mask()
    if cartoon is None or not np.any(cartoon):
        return bonds
    try:
        classes = classify_atoms(atoms)
        polymer = np.asarray(classes.polymer, dtype=bool)
    except Exception:
        return bonds
    if polymer.shape[0] != cartoon.shape[0]:
        return bonds
    hidden = hidden_backbone_bonds(atoms, bonds, cartoon, polymer)
    return bonds[~hidden]


def scoped_bonds(ctx, bonds: np.ndarray) -> np.ndarray:
    """Keep the bonds whose **both** atoms the representation may draw.

    The representation's scope (``show sticks, resi 5``) narrowed by the
    rows visible at all (the hierarchy's hiding, the chosen resolution,
    what the frame lacks) -- the same two-part question every builder asks,
    answered by ``BuildContext.drawable_rows``. ``None`` (no scope, nothing
    hidden) draws every bond; an **empty** mask draws none, which is why the
    mask is not read as "unscoped" when it is merely exhausted.
    """
    pts = ctx.all_atom_coords
    n_atoms = 0 if pts is None else int(np.asarray(pts).shape[0])
    rows = ctx.viewer.drawable_rows(ctx.rep.mask, n_atoms)
    if rows is None or bonds.shape[0] == 0:
        return bonds
    keep = np.asarray(rows, dtype=bool)
    return bonds[keep[bonds[:, 0]] & keep[bonds[:, 1]]]


def atom_colors(ctx, n_atoms: int) -> np.ndarray:
    """Per-atom RGBA to colour bonds with, as an ``(n, 4)`` array.

    ``BuildContext.atom_colors()`` is the viewer's own answer -- per-atom
    overrides, then the per-residue colours, then element colours, which is
    how you read atom identity off a wireframe. The grey fallback keeps a
    bond list renderable when even that has nothing to say.
    """
    rgba = ctx.atom_colors()
    if rgba is None or np.asarray(rgba).shape[0] != n_atoms:
        return np.full((n_atoms, 4), (0.8, 0.8, 0.8, 1.0), dtype=float)
    return np.asarray(rgba, dtype=float)


def representation_color(ctx, name: str) -> np.ndarray | None:
    """PyMOL's per-representation colour override (``stick_color``), or ``None``.

    Read where it is used, never cached on the object: ``set stick_color,
    red`` has to reach the next frame, and caching it is what made three
    other settings inert before. The override wins over every per-atom
    colour, which is what a per-representation override means.
    """
    from ...core.colors import as_rgba

    spec = ctx.display("colors").get(f"{name}_color")
    if spec is None:
        return None
    parsed = as_rgba(spec)
    if parsed is None:
        return None
    rgba = np.asarray(parsed, dtype=float)
    return rgba if np.isfinite(rgba).all() else None


__all__ = [
    "atom_colors",
    "representation_color",
    "scoped_bonds",
    "side_chain_filtered",
]
